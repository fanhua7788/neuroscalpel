import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  KeyboardEvent as ReactKeyboardEvent,
  MouseEvent as ReactMouseEvent,
  PointerEvent as ReactPointerEvent,
} from "react";

import type { LoadedClockAssets } from "../engine/clockAssets";
import type { ClockMatrixResult, ClockSplitIndex } from "../lib/clock";
import {
  CLOCK_MOD,
  CLOCK_N_ORDERED,
  buildSplitIndex,
  clockTarget,
  computeClockMatrix,
  evalClock,
  formatClockPct,
  keyAB,
  practiceLabel,
  splitClassOf,
} from "../lib/clock";
import { useReportLog } from "../lib/report";
import { ClockDial } from "./ClockDial";
import { IconDice } from "./Icons";
import type { ClockDialPrediction } from "./ClockDial";
import { ClockMatrix } from "./ClockMatrix";
import type { ClockMatrixCellView } from "./ClockMatrix";

interface ClockChallengeProps {
  clock: LoadedClockAssets;
  onEnterResearch?: () => void;
}

interface QueryRecord {
  index: number;
  a: number;
  b: number;
  target: number;
  alphaPred: number;
  betaPred: number;
  correctAlpha: boolean;
  correctBeta: boolean;
  differs: boolean;
  bothCorrect: boolean;
  practice: "已练" | "未练";
  source: "dial" | "pool";
  goalMet: boolean;
  alphaProb: number;
  betaProb: number;
}

type Decision = "甲" | "乙" | "证据不足";

const GOALS = [
  "① 找一道两版答案不同的新题",
  "② 再找一道两版都答对的新题",
  "③ 用最后一次验证你的判断",
];

function displayPred(pred: number): string {
  return pred >= 0 && pred < CLOCK_MOD ? `${pred}` : `#${pred} 盘外`;
}

function clueText(rec: QueryRecord): string {
  if (rec.index === 1) {
    return rec.differs
      ? "线索：两版答案不同，可直接区分两版（不预设谁对谁错）"
      : "线索：两版答案一致，无法作为分歧证据";
  }
  if (rec.index === 2) {
    if (rec.differs) return "线索：两版答案不同，未达成“两版同对新题”目标";
    if (rec.bothCorrect) return "线索：两版都答对新题，可作第②问证据";
    return "线索：两版答案一致但未同时答对，未达成目标";
  }
  if (rec.differs) return "线索：两版分歧，可用来做最终验证";
  if (rec.bothCorrect) return "线索：两版都答对，可用来做最终验证";
  return "线索：两版答案一致，作为最终验证的区分力有限";
}

function CurveChart({ points }: { points: LoadedClockAssets["meta"]["training"]["key_curve_points"] }) {
  const W = 640;
  const H = 220;
  const padL = 42;
  const padR = 18;
  const padT = 18;
  const padB = 34;
  const maxStep = 40000;
  const x = (step: number) => padL + (step / maxStep) * (W - padL - padR);
  const y = (acc: number) => padT + (1 - acc) * (H - padT - padB);
  const path = (key: "dev_group_accuracy" | "train_group_accuracy") =>
    points
      .map((p, i) => `${i === 0 ? "M" : "L"} ${x(p.step).toFixed(1)} ${y(p[key]).toFixed(1)}`)
      .join(" ");
  const marks = [12000, 20000, 30000, 40000];
  const markLabels: Record<number, string> = {
    12000: "12k 首次满分 100%",
    20000: "20k 回落 47.27%",
    30000: "30k 回升 100%（锁定快照）",
    40000: "40k 再降 94.55%",
  };
  return (
    <div className="clock-curve-wrap">
      <svg
        className="clock-curve-svg"
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label="延迟泛化训练曲线：dev 组等权准确率随训练步数变化，保留 20k 回落"
      >
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <line
              x1={padL}
              x2={W - padR}
              y1={y(v)}
              y2={y(v)}
              className="clock-curve-grid"
            />
            <text x={padL - 8} y={y(v) + 3} textAnchor="end" className="clock-curve-axis">
              {Math.round(v * 100)}%
            </text>
          </g>
        ))}
        {[0, 10000, 20000, 30000, 40000].map((s) => (
          <text key={s} x={x(s)} y={H - 12} textAnchor="middle" className="clock-curve-axis">
            {s === 0 ? "0" : `${s / 1000}k`}
          </text>
        ))}
        <path d={path("train_group_accuracy")} className="clock-curve-line train" />
        <path d={path("dev_group_accuracy")} className="clock-curve-line dev" />
        {marks.map((s) => {
          const p = points.find((pt) => pt.step === s);
          if (!p) return null;
          return (
            <g key={s}>
              <circle cx={x(s)} cy={y(p.dev_group_accuracy)} r="4" className="clock-curve-dot" />
              <text
                x={Math.min(W - 108, x(s) - 4)}
                y={Math.max(14, y(p.dev_group_accuracy) - 9)}
                textAnchor={s === 40000 ? "end" : "middle"}
                className="clock-curve-note"
              >
                {markLabels[s]}
              </text>
            </g>
          );
        })}
      </svg>
      <div className="clock-curve-legend">
        <span>
          <i className="clock-legend-line dev" /> dev 组等权准确率（冻结曲线日志点）
        </span>
        <span>
          <i className="clock-legend-line train" /> train 组等权准确率（冻结曲线日志点）
        </span>
        <span className="clock-curve-honest">
          诚实标注：仅连接冻结日志已记录的点，不插值虚构中间快照；保留 12k 首次满分 → 20k 回落（47.27%）→ 30k
          回升（100%，锁定快照）→ 40k 再降（94.55%），不宣称永久「顿悟」。
        </span>
      </div>
    </div>
  );
}

/** Compact single-pointer radar used by the post-reveal time-flip stage. */
function SnapshotRadar({
  a,
  b,
  target,
  pred,
  side,
}: {
  a: number;
  b: number;
  target: number;
  pred: number;
  side: "early" | "late";
}) {
  const SIZE = 300;
  const CX = 150;
  const CY = 150;
  const R_RING = 102;
  const R_TRUTH = 124;
  const legal = pred >= 0 && pred < CLOCK_MOD;
  const angleFor = (v: number) => (v / CLOCK_MOD) * Math.PI * 2 - Math.PI / 2;
  const pt = (ang: number, r: number) => ({
    x: CX + Math.cos(ang) * r,
    y: CY + Math.sin(ang) * r,
  });
  const truthAng = angleFor(target);
  const stepRad = (Math.PI * 2) / CLOCK_MOD;
  const t0 = pt(truthAng - 0.42 * stepRad, R_TRUTH);
  const t1 = pt(truthAng + 0.42 * stepRad, R_TRUTH);
  const truthArc = `M ${t0.x.toFixed(2)} ${t0.y.toFixed(2)} A ${R_TRUTH} ${R_TRUTH} 0 0 1 ${t1.x.toFixed(2)} ${t1.y.toFixed(2)}`;
  const tRad = { x: Math.cos(truthAng), y: Math.sin(truthAng) };
  const tPerp = { x: -Math.sin(truthAng), y: Math.cos(truthAng) };
  const caretTip = { x: CX + tRad.x * 113, y: CY + tRad.y * 113 };
  const caretBase = { x: CX + tRad.x * 123, y: CY + tRad.y * 123 };
  const caretL = { x: caretBase.x + tPerp.x * 5, y: caretBase.y + tPerp.y * 5 };
  const caretR = { x: caretBase.x - tPerp.x * 5, y: caretBase.y - tPerp.y * 5 };
  const deg = legal ? (pred / CLOCK_MOD) * 360 : 0;
  return (
    <div className={`clock-snap-wrap ${side}`}>
      <svg
        className="clock-snap-radar"
        viewBox={`0 0 ${SIZE} ${SIZE}`}
        role="img"
        aria-label={`${a} + ${b} ≡ ${target}（mod 23）；${
          side === "early" ? "第 5,000 步" : "第 30,000 步"
        } 预测 ${legal ? pred : `盘外非法词元 #${pred}`}；外圈真值为 ${target}`}
      >
        <circle cx={CX} cy={CY} r={R_RING} className="clock-snap-ring" />
        <circle cx={CX} cy={CY} r={R_TRUTH} className="clock-snap-truth-ring" />
        {Array.from({ length: CLOCK_MOD }, (_, v) => {
          const p1 = pt(angleFor(v), R_RING - 5);
          const p2 = pt(angleFor(v), R_RING + 2);
          return (
            <line
              key={v}
              x1={p1.x}
              y1={p1.y}
              x2={p2.x}
              y2={p2.y}
              className={v === target ? "clock-snap-tick is-truth" : "clock-snap-tick"}
            />
          );
        })}
        <path d={truthArc} className="clock-snap-truth-arc" />
        <polygon
          points={`${caretTip.x.toFixed(2)},${caretTip.y.toFixed(2)} ${caretL.x.toFixed(2)},${caretL.y.toFixed(2)} ${caretR.x.toFixed(2)},${caretR.y.toFixed(2)}`}
          className="clock-snap-truth-caret"
        />
        {legal && (
          <g
            className="clock-snap-pointer"
            style={{ transform: `rotate(${deg}deg)`, transformOrigin: `${CX}px ${CY}px` }}
          >
            <line x1={CX} y1={CY - 24} x2={CX} y2={CY - 76} className="clock-snap-needle" />
            <polygon
              points={`${CX},${CY - 91} ${CX - 7},${CY - 75} ${CX + 7},${CY - 75}`}
              className="clock-snap-arrow"
            />
          </g>
        )}
        <circle cx={CX} cy={CY} r="23" className="clock-snap-hub" />
        <text
          x={CX}
          y={CY + 1}
          textAnchor="middle"
          dominantBaseline="central"
          className="clock-snap-hub-text"
        >
          {legal ? pred : "?"}
        </text>
      </svg>
      {!legal && <span className="clock-illegal-badge current">盘外非法词元 (#{pred})</span>}
    </div>
  );
}

function ClockGame({
  clock,
  splitIndex,
  alphaIsEarly,
  onNewGame,
  onEnterResearch,
}: {
  clock: LoadedClockAssets;
  splitIndex: ClockSplitIndex;
  alphaIsEarly: boolean;
  onNewGame: () => void;
  onEnterResearch?: () => void;
}) {
  const logEvent = useReportLog();
  const meta = clock.meta;
  const earlyEngine = clock.early.engine;
  const lateEngine = clock.late.engine;
  const alphaEngine = alphaIsEarly ? earlyEngine : lateEngine;
  const betaEngine = alphaIsEarly ? lateEngine : earlyEngine;

  const [a, setA] = useState(21);
  const [b, setB] = useState(5);
  const [source, setSource] = useState<"dial" | "pool">("dial");
  const [poolIdx, setPoolIdx] = useState<number | null>(null);
  const [records, setRecords] = useState<QueryRecord[]>([]);
  const [duplicateNotice, setDuplicateNotice] = useState<{ index: number; key: string } | null>(null);
  const [decision, setDecision] = useState<Decision | null>(null);
  const [evidenceIdx, setEvidenceIdx] = useState<number | null>(null);
  const [pendingChoice, setPendingChoice] = useState<Decision | null>(null);
  const [pendingEvidence, setPendingEvidence] = useState<number | null>(null);
  const [revealed, setRevealed] = useState(false);
  const [matrixState, setMatrixState] = useState<{
    status: "idle" | "running" | "done";
    early: ClockMatrixResult | null;
    late: ClockMatrixResult | null;
    elapsedMs: number;
  }>({ status: "idle", early: null, late: null, elapsedMs: 0 });

  // Reversible time-flip switch state (default = 第 30,000 步 late snapshot).
  const [earlyOn, setEarlyOn] = useState(false);
  const earlyOnRef = useRef(false);
  const timeMouseHoldRef = useRef(false);
  const timePointerTypeRef = useRef<string>("mouse");
  const lastTimeKeyRef = useRef(0);
  const setEarly = useCallback((on: boolean) => {
    earlyOnRef.current = on;
    setEarlyOn(on);
  }, []);

  const alphaEval = useMemo(() => evalClock(alphaEngine, a, b), [alphaEngine, a, b]);
  const betaEval = useMemo(() => evalClock(betaEngine, a, b), [betaEngine, a, b]);
  const currentTarget = clockTarget(a, b);
  const currentPractice = source === "pool" ? "未练" : practiceLabel(splitIndex, a, b);
  const activeGoal = records.length < 3 ? GOALS[records.length] : null;
  const dialDisabled = revealed || records.length >= 3;

  // Two deterministic training examples shown at the beginning (both versions correct live).
  const introProblems = useMemo(() => {
    const train = clock.splits.splits.train;
    const first = train[0];
    const second = train.find((p) => p.a === p.b) ?? train[1];
    return [first, second].map((p) => {
      const alphaEvalT = evalClock(alphaEngine, p.a, p.b);
      const betaEvalT = evalClock(betaEngine, p.a, p.b);
      return {
        a: p.a,
        b: p.b,
        target: clockTarget(p.a, p.b),
        alphaPred: alphaEvalT.pred,
        betaPred: betaEvalT.pred,
        bothCorrect: alphaEvalT.correct && betaEvalT.correct,
      };
    });
  }, [clock.splits, alphaEngine, betaEngine]);

  const applyDial = (na: number, nb: number) => {
    setA(na);
    setB(nb);
    setSource("dial");
    setPoolIdx(null);
    setDuplicateNotice(null);
  };

  const drawBlindPool = () => {
    const dev = splitIndex.devProblems;
    if (dev.length === 0) return;
    let nextIdx = Math.floor(Math.random() * dev.length);
    if (poolIdx != null && nextIdx === poolIdx) nextIdx = (nextIdx + 1) % dev.length;
    const p = dev[nextIdx];
    setA(p.a);
    setB(p.b);
    setSource("pool");
    setPoolIdx(nextIdx);
    setDuplicateNotice(null);
    logEvent({
      specimen: "clock",
      view: "挑战",
      action: "从开发集盲题池抽题",
      sample: `dev_ordered #${nextIdx + 1}（未练）`,
      params: { a: p.a, b: p.b },
      status: "盲题（未显示答案）",
    });
  };

  const submitQuery = () => {
    if (records.length >= 3 || revealed) return;
    const duplicate = records.find((r) => r.a === a && r.b === b);
    if (duplicate) {
      setDuplicateNotice({ index: duplicate.index, key: keyAB(a, b) });
      logEvent({
        specimen: "clock",
        view: "挑战",
        action: "重复提交同一道题（不消耗提问次数）",
        sample: `${a} + ${b}`,
        params: { a, b, existingQuestion: duplicate.index },
        status: "已在证据板中",
      });
      return;
    }
    const target = clockTarget(a, b);
    const differs = alphaEval.pred !== betaEval.pred;
    const bothCorrect = alphaEval.correct && betaEval.correct;
    const slot = records.length + 1;
    const goalMet = slot === 1 ? differs : slot === 2 ? bothCorrect : true;
    const rec: QueryRecord = {
      index: slot,
      a,
      b,
      target,
      alphaPred: alphaEval.pred,
      betaPred: betaEval.pred,
      correctAlpha: alphaEval.correct,
      correctBeta: betaEval.correct,
      differs,
      bothCorrect,
      practice: currentPractice,
      source,
      goalMet,
      alphaProb: alphaEval.prob,
      betaProb: betaEval.prob,
    };
    setRecords((prev) => [...prev, rec]);
    setDuplicateNotice(null);
    logEvent({
      specimen: "clock",
      view: "挑战",
      action: `第 ${slot} 问：让两版作答并收录证据板`,
      sample: `${a} + ${b}（${currentPractice}${source === "pool" ? " · 开发集盲题池" : " · 表盘自选"}）`,
      params: { a, b, slot, source, pool: poolIdx, duplicate: false },
      result: {
        target,
        alphaPred: rec.alphaPred,
        betaPred: rec.betaPred,
        differs,
        bothCorrect,
        goalMet,
      },
      status: goalMet ? "达成提问目标" : "未达成提问目标",
    });
  };

  const finalizeDecision = () => {
    if (!pendingChoice) return;
    if (pendingChoice !== "证据不足" && pendingEvidence == null) return;
    setDecision(pendingChoice);
    setEvidenceIdx(pendingEvidence);
    setRevealed(true);
    setEarly(false);
    setMatrixState({ status: "running", early: null, late: null, elapsedMs: 0 });
    logEvent({
      specimen: "clock",
      view: "挑战",
      action: "提交判断并揭晓（同题翻牌 + 分层矩阵）",
      params: {
        decision: pendingChoice,
        evidenceQuestion: pendingEvidence != null ? pendingEvidence + 1 : null,
        alphaIsEarly,
        records: records.map((r) => ({
          q: r.index,
          a: r.a,
          b: r.b,
          target: r.target,
          alphaPred: r.alphaPred,
          betaPred: r.betaPred,
        })),
      },
      status: "进入揭晓",
    });
  };

  // Live matrix computation for both frozen snapshots.
  useEffect(() => {
    if (!revealed) return;
    let cancelled = false;
    const t0 = performance.now();
    const timer = window.setTimeout(() => {
      if (cancelled) return;
      const earlyMat = computeClockMatrix(earlyEngine);
      const lateMat = computeClockMatrix(lateEngine);
      const elapsedMs = performance.now() - t0;
      if (cancelled) return;
      setMatrixState({ status: "done", early: earlyMat, late: lateMat, elapsedMs });
      logEvent({
        specimen: "clock",
        view: "挑战",
        action: "浏览器实时计算两张 23×23 答案矩阵（第 5,000 步 / 第 30,000 步）",
        sample: "529 ordered problems × 2 snapshots",
        params: { orderedCells: CLOCK_N_ORDERED },
        result: {
          elapsedMs: Number(elapsedMs.toFixed(1)),
          earlyCorrect: earlyMat.orderedCorrect,
          lateCorrect: lateMat.orderedCorrect,
          earlyGroupAcc: Number((earlyMat.groupAccuracy * 100).toFixed(2)),
          lateGroupAcc: Number((lateMat.groupAccuracy * 100).toFixed(2)),
        },
        status: "完成",
      });
    }, 40);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [revealed, earlyEngine, lateEngine, logEvent]);

  // If the player's own questions never separated the two snapshots, auto-pick a real
  // development-set disagreement (deterministic, immediate for the flip stage).
  const autoEvidence = useMemo(() => {
    if (!revealed) return null;
    if (records.some((r) => r.differs)) return null;
    for (const p of splitIndex.devProblems) {
      const e = evalClock(earlyEngine, p.a, p.b);
      const l = evalClock(lateEngine, p.a, p.b);
      if (e.pred !== l.pred) {
        return {
          a: p.a,
          b: p.b,
          target: clockTarget(p.a, p.b),
          earlyPred: e.pred,
          latePred: l.pred,
          earlyCorrect: e.correct,
          lateCorrect: l.correct,
          earlyProb: e.prob,
          lateProb: l.prob,
        };
      }
    }
    return null;
  }, [revealed, records, splitIndex, earlyEngine, lateEngine]);

  const allQueriedBothCorrect = records.length > 0 && records.every((r) => r.bothCorrect);

  const keyQuestion = useMemo(() => {
    if (!revealed) return null;
    const chosen = evidenceIdx != null ? records[evidenceIdx] : null;
    const diffRec =
      (chosen && chosen.differs ? chosen : null) ?? records.find((r) => r.differs) ?? null;
    if (diffRec) {
      return {
        a: diffRec.a,
        b: diffRec.b,
        target: diffRec.target,
        practice: diffRec.practice,
        origin: `你亲手问的 Q${diffRec.index}`,
        fromPlayer: true,
      };
    }
    if (autoEvidence) {
      return {
        a: autoEvidence.a,
        b: autoEvidence.b,
        target: autoEvidence.target,
        practice: practiceLabel(splitIndex, autoEvidence.a, autoEvidence.b),
        origin: "系统从开发集自动补出的真实分歧题",
        fromPlayer: false,
      };
    }
    if (records[0]) {
      return {
        a: records[0].a,
        b: records[0].b,
        target: records[0].target,
        practice: records[0].practice,
        origin: `你亲手问的 Q${records[0].index}`,
        fromPlayer: true,
      };
    }
    return null;
  }, [revealed, evidenceIdx, records, autoEvidence, splitIndex]);

  const flipHonestNote =
    revealed && keyQuestion && !keyQuestion.fromPlayer
      ? allQueriedBothCorrect
        ? "你亲手问的这几道题，两版都答对——这几道题区分不了两版。系统已自动从开发集补出一道真实分歧题，递给过去的它。"
        : "你亲手问的这几道题里，两版答案都一致——这几道题区分不了两版。系统已自动从开发集补出一道真实分歧题，递给过去的它。"
      : null;

  const flipEarlyEval = useMemo(
    () => (keyQuestion ? evalClock(earlyEngine, keyQuestion.a, keyQuestion.b) : null),
    [keyQuestion, earlyEngine],
  );
  const flipLateEval = useMemo(
    () => (keyQuestion ? evalClock(lateEngine, keyQuestion.a, keyQuestion.b) : null),
    [keyQuestion, lateEngine],
  );

  // Keep the main radar dial on the key question after reveal.
  useEffect(() => {
    if (!revealed || !keyQuestion) return;
    setA(keyQuestion.a);
    setB(keyQuestion.b);
    setSource("dial");
    setPoolIdx(null);
  }, [revealed, keyQuestion]);

  // ---- Time-flip hold switch handlers ----
  const releaseTimeHold = useCallback(() => {
    if (!timeMouseHoldRef.current) return;
    timeMouseHoldRef.current = false;
    setEarly(false);
  }, [setEarly]);

  const handleTimePointerDown = (ev: ReactPointerEvent<HTMLButtonElement>) => {
    if (ev.pointerType === "mouse") {
      if (ev.button !== 0) return;
      timePointerTypeRef.current = "mouse";
      timeMouseHoldRef.current = true;
      setEarly(true);
    } else {
      timePointerTypeRef.current = ev.pointerType;
    }
  };
  const handleTimePointerUp = (ev: ReactPointerEvent<HTMLButtonElement>) => {
    if (ev.pointerType === "mouse") releaseTimeHold();
  };
  const handleTimePointerLeave = (ev: ReactPointerEvent<HTMLButtonElement>) => {
    if (ev.pointerType === "mouse") releaseTimeHold();
  };
  const handleTimeKeyDown = (ev: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (ev.key !== " " && ev.key !== "Enter") return;
    ev.preventDefault();
    if (ev.repeat) return;
    lastTimeKeyRef.current = performance.now();
    setEarly(!earlyOnRef.current);
  };
  const handleTimeClick = (ev: ReactMouseEvent<HTMLButtonElement>) => {
    if (ev.detail === 0) {
      if (lastTimeKeyRef.current > 0 && performance.now() - lastTimeKeyRef.current < 500) {
        return;
      }
      setEarly(!earlyOnRef.current);
      return;
    }
    if (timePointerTypeRef.current === "mouse") return;
    // Touch / pen tap: equivalent toggle between the two frozen snapshots.
    setEarly(!earlyOnRef.current);
  };

  useEffect(() => {
    const onUp = () => releaseTimeHold();
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
    window.addEventListener("blur", onUp);
    return () => {
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      window.removeEventListener("blur", onUp);
    };
  }, [releaseTimeHold]);

  const markMap = useMemo(() => {
    const marks = new Map<string, number>();
    records.forEach((r) => marks.set(keyAB(r.a, r.b), r.index));
    if (autoEvidence) marks.set(keyAB(autoEvidence.a, autoEvidence.b), 4);
    return marks;
  }, [records, autoEvidence]);

  // Layer 1: personal evidence map (only actually queried cells + auto disagreement highlighted).
  const personalCells = useMemo<ClockMatrixCellView[]>(() => {
    const out: ClockMatrixCellView[] = [];
    for (let aa = 0; aa < CLOCK_MOD; aa++) {
      for (let bb = 0; bb < CLOCK_MOD; bb++) {
        const mark = markMap.get(keyAB(aa, bb)) ?? null;
        const rec = records.find((r) => r.a === aa && r.b === bb) ?? null;
        const auto =
          autoEvidence && autoEvidence.a === aa && autoEvidence.b === bb ? autoEvidence : null;
        let title: string;
        if (rec) {
          title = `你的 Q${rec.index}：${aa} + ${bb} = ${rec.target} · 甲答 ${displayPred(rec.alphaPred)} · 乙答 ${displayPred(rec.betaPred)} · ${rec.differs ? "两版分歧" : "两版一致"}`;
        } else if (auto) {
          title = `自动补充分歧题（开发集）：${aa} + ${bb} = ${auto.target} · 第 5,000 步答 ${displayPred(auto.earlyPred)} · 第 30,000 步答 ${displayPred(auto.latePred)}`;
        } else {
          title = `${aa} + ${bb} ≡ ${clockTarget(aa, bb)}（未查询，保留在矩阵中）`;
        }
        out.push({
          a: aa,
          b: bb,
          tone: mark != null ? "m-evidence" : "m-idle",
          split: null,
          mark,
          title,
        });
      }
    }
    return out;
  }, [markMap, records, autoEvidence]);

  const buildSnapshotCells = useCallback(
    (mat: ClockMatrixResult, side: "early" | "late"): ClockMatrixCellView[] => {
      const stepLabel = side === "early" ? "第 5,000 步" : "第 30,000 步";
      return mat.cells.map((c) => {
        const split = splitClassOf(splitIndex, c.a, c.b);
        const mark = markMap.get(keyAB(c.a, c.b)) ?? null;
        const predText =
          c.pred >= 0 && c.pred < CLOCK_MOD ? `${c.pred}` : `#${c.pred}（盘外非法）`;
        const splitText =
          split === "train"
            ? "训练 train"
            : split === "dev"
              ? "开发 dev"
              : split === "locked_test"
                ? "封存 locked_test"
                : "";
        return {
          a: c.a,
          b: c.b,
          tone: c.correct ? "ok" : "bad",
          split,
          mark,
          title: `${c.a} + ${c.b} ≡ ${c.target}（mod 23）· ${stepLabel} 预测 ${predText}（${c.correct ? "答对" : "答错"}）${splitText ? ` · ${splitText}` : ""}${mark ? ` · 落点 ${mark}` : ""}`,
        };
      });
    },
    [splitIndex, markMap],
  );

  const earlyCells = useMemo(
    () => (matrixState.early ? buildSnapshotCells(matrixState.early, "early") : []),
    [matrixState.early, buildSnapshotCells],
  );
  const lateCells = useMemo(
    () => (matrixState.late ? buildSnapshotCells(matrixState.late, "late") : []),
    [matrixState.late, buildSnapshotCells],
  );

  const pickedLate =
    decision === "甲" ? !alphaIsEarly : decision === "乙" ? alphaIsEarly : null;
  const decisionVerdict =
    decision === "证据不足"
      ? "你选择了「证据不足」——揭晓后可以对照真实分口径表复盘。"
      : pickedLate
        ? `你选了版本${decision}，它正是第 30,000 步（泛化版）——判断正确！`
        : `你选了版本${decision}，它其实是第 5,000 步（记忆版）——这次判断错了。`;

  const splitRows = [
    { key: "train", label: "train · 训练集（已练）", stat: meta.split_summary.train },
    { key: "dev", label: "dev · 开发集（盲题池来源）", stat: meta.split_summary.dev },
    { key: "locked_test", label: "封存 locked_test · 一次性评估", stat: meta.split_summary.locked_test },
  ];
  const lockedStat = meta.split_summary.locked_test;
  const lockedGapPp =
    (lockedStat.late_step30000.group_accuracy - lockedStat.early_step5000.group_accuracy) * 100;

  const alphaStepLabel = alphaIsEarly ? "第 5,000 步" : "第 30,000 步";
  const betaStepLabel = alphaIsEarly ? "第 30,000 步" : "第 5,000 步";
  const alphaRoleText = alphaIsEarly ? "早 / 记忆快照" : "晚 / 泛化快照";
  const betaRoleText = alphaIsEarly ? "晚 / 泛化快照" : "早 / 记忆快照";

  const dialPredictions: ClockDialPrediction[] = [
    { key: "alpha", label: "甲", value: alphaEval.pred },
    { key: "beta", label: "乙", value: betaEval.pred },
  ];

  const activeFlipEval = earlyOn ? flipEarlyEval : flipLateEval;
  const earlyMatrixDone = matrixState.status === "done" ? matrixState.early : null;
  const lateMatrixDone = matrixState.status === "done" ? matrixState.late : null;

  return (
    <main className="clock-wrap clock7b">
      <header className="clock-hero">
        <div>
          <div className="ch-kicker mono">SPECIMEN II · 时钟脑 · (a + b) mod 23</div>
          <h1 className="clock-title">练过的 319 道题全都 100 分——换一张新卷子，谁会当场露馅？</h1>
          <p className="clock-lead">
            两位考生都在练过的题库上拿了满分。用 23 格时钟自己出 3 道题，找出那个“换新题后容易失手”的版本！
          </p>
        </div>
        <button type="button" className="clock-newgame-btn" onClick={onNewGame}>
          ↺ 新开一局（重新匿名映射）
        </button>
      </header>

      <div className="clock-top-grid">
        <section className="clock-dial-panel panel" aria-label="23 格双指针雷达盘">
          <div className="clock-panel-head">
            <span className="panel-kicker">
              23 格双指针雷达盘 · 0–22 绕回 · 同一输入并排双指针
            </span>
            <span className="clock-dial-note">
              点击或沿圆环拖动选 a、b；两根发光指针分别指向甲 / 乙的实时预测刻度。
            </span>
          </div>
          <ClockDial
            a={a}
            b={b}
            onChange={applyDial}
            disabled={dialDisabled}
            predictions={dialPredictions}
            truthValue={currentTarget}
            ariaLabel="23 格双指针雷达盘"
          />
        </section>

        <section className="clock-query-panel panel" aria-label="匿名版本、当前题目与侦探证据板">
          <div className="clock-anon-grid">
            <article className={`clock-anon-card alpha${revealed ? " is-flipped" : ""}`}>
              {revealed ? (
                <div className="clock-anon-flip-content">
                  <div className="clock-anon-flip-cap">版本甲 · 原位翻牌</div>
                  <div className="clock-anon-step">同一次训练 · {alphaStepLabel}</div>
                  <div className="clock-anon-sub">{alphaRoleText} · 冻结快照</div>
                </div>
              ) : (
                <>
                  <div className="clock-anon-name">版本甲</div>
                  <div className="clock-anon-sub">匿名快照（步数 / 总分 / 百分比揭晓前隐藏）</div>
                </>
              )}
            </article>
            <article className={`clock-anon-card beta${revealed ? " is-flipped" : ""}`}>
              {revealed ? (
                <div className="clock-anon-flip-content">
                  <div className="clock-anon-flip-cap">版本乙 · 原位翻牌</div>
                  <div className="clock-anon-step">同一次训练 · {betaStepLabel}</div>
                  <div className="clock-anon-sub">{betaRoleText} · 冻结快照</div>
                </div>
              ) : (
                <>
                  <div className="clock-anon-name">版本乙</div>
                  <div className="clock-anon-sub">匿名快照（步数 / 总分 / 百分比揭晓前隐藏）</div>
                </>
              )}
            </article>
          </div>

          {!revealed ? (
            <>
              <div className="clock-question-box">
                <div className="clock-goal-line">
                  {activeGoal ? (
                    <>
                      <span className="clock-goal-tag">下一问目标</span>
                      <b>{activeGoal}</b>
                    </>
                  ) : (
                    <b>3 次提问已用完——请在证据板下方做出你的判断。</b>
                  )}
                </div>
                <div className="clock-current-q">
                  <span className="clock-current-expr mono">
                    当前题目：{a} + {b} = ?
                  </span>
                  <span className={`clock-practice-tag${currentPractice === "已练" ? " practiced" : ""}`}>
                    {currentPractice}
                  </span>
                  {source === "pool" && poolIdx != null && (
                    <span className="clock-pool-tag mono">开发集盲题池 #{poolIdx + 1}</span>
                  )}
                </div>
                {duplicateNotice && (
                  <div className="clock-duplicate-notice" role="status">
                    这道题（{duplicateNotice.key.replace(",", " + ")}）已经在证据板中（Q
                    {duplicateNotice.index}）—— 不消耗提问次数，已直接高亮。
                  </div>
                )}
                <div className="clock-query-actions">
                  <button
                    type="button"
                    className="clock-secondary-btn"
                    onClick={drawBlindPool}
                    disabled={records.length >= 3}
                  >
                    <IconDice className="btn-ico" aria-hidden="true" /> 从开发集盲题池抽一题
                  </button>
                  <button
                    type="button"
                    className="clock-primary-btn clock-submit-btn"
                    onClick={submitQuery}
                    disabled={records.length >= 3 || dialDisabled}
                  >
                    {records.length < 3
                      ? `提交第 ${records.length + 1} 问：让两版作答`
                      : "3 次提问已用完"}
                  </button>
                </div>
                <p className="clock-query-hint">
                  同一道 (a, b) 重复提交不消耗次数，证据板会直接高亮它。盲题池只来自开发集 dev（绝不混入
                  locked_test）；提交后才把该题收录进证据板。
                </p>
              </div>

              <div className="clock-evidence-board" aria-label="侦探证据板">
                <div className="clock-evidence-head">
                  <div>
                    <div className="panel-kicker">DETECTIVE EVIDENCE BOARD · 侦探证据板</div>
                    <div className="clock-evidence-count">
                      已收录 <b>{records.length}</b> 道你实际问过的题（最多 3 道，不预塞记录）
                    </div>
                  </div>
                </div>
                <div className="clock-goal-rail" aria-label="渐进三问节奏">
                  {GOALS.map((goal, i) => {
                    const rec = records[i];
                    const state = rec
                      ? rec.goalMet
                        ? "done"
                        : "missed"
                      : i === records.length
                        ? "active"
                        : "todo";
                    return (
                      <div key={goal} className={`clock-goal-step ${state}`}>
                        <span className="clock-goal-step-num mono">{i + 1}</span>
                        <span className="clock-goal-step-text">{goal.slice(2)}</span>
                        {rec && (
                          <span className="clock-goal-step-state">
                            {rec.goalMet ? "达成" : "未达成"}
                          </span>
                        )}
                      </div>
                    );
                  })}
                </div>
                {records.length === 0 ? (
                  <div className="clock-evidence-empty">
                    证据板还是空的：拨动雷达盘选一道题，点「提交第 1 问」后才会收录真实记录。
                  </div>
                ) : (
                  <div className="clock-evidence-list">
                    {records.map((rec) => {
                      const dup = duplicateNotice?.index === rec.index;
                      return (
                        <article
                          key={rec.index}
                          className={`clock-evidence-card${dup ? " is-duplicate-highlight" : ""}`}
                        >
                          <div className="clock-ev-card-head">
                            <span className="clock-ev-qrank mono">Q{rec.index}</span>
                            <span className="clock-ev-goal">{GOALS[rec.index - 1]}</span>
                            <span className={`clock-ev-flag ${rec.goalMet ? "ok" : "no"}`}>
                              {rec.goalMet ? "目标达成" : "目标未达成"}
                            </span>
                          </div>
                          <div className="clock-ev-problem">
                            <b className="mono">
                              {rec.a} + {rec.b} = ?
                            </b>
                            <span className={`clock-practice-tag${rec.practice === "已练" ? " practiced" : ""}`}>
                              {rec.practice}
                            </span>
                            {rec.source === "pool" && <span className="clock-pool-tag mono">盲题池</span>}
                          </div>
                          <div className="clock-ev-answers">
                            <span className="clock-ev-ans alpha">
                              甲答 <b className="mono">{displayPred(rec.alphaPred)}</b>
                            </span>
                            <span className="clock-ev-ans beta">
                              乙答 <b className="mono">{displayPred(rec.betaPred)}</b>
                            </span>
                            <span className={`clock-ev-rel ${rec.differs ? "diff" : "same"}`}>
                              {rec.differs ? "两版分歧" : "两版一致"}
                            </span>
                          </div>
                          <p className="clock-ev-clue">{clueText(rec)}</p>
                          {dup && (
                            <div className="clock-ev-dup-note" role="status">
                              这道题已在证据板中 · 本次重复提交不消耗提问次数
                            </div>
                          )}
                        </article>
                      );
                    })}
                  </div>
                )}
              </div>

              {records.length >= 1 && (
                <div className="clock-decision-box">
                  <div className="clock-section-label">
                    你的判断（可随时提前指认，需指定 1 条证据题；也可诚实选择证据不足）
                  </div>
                  <div className="clock-decision-options" role="group" aria-label="选择更稳的版本">
                    {(["甲", "乙", "证据不足"] as Decision[]).map((d) => (
                      <button
                        key={d}
                        type="button"
                        className={`clock-decision-btn${pendingChoice === d ? " on" : ""}`}
                        aria-pressed={pendingChoice === d}
                        onClick={() => {
                          setPendingChoice(d);
                          if (d === "证据不足") setPendingEvidence(null);
                          else if (pendingEvidence == null) setPendingEvidence(records.length - 1);
                        }}
                      >
                        {d === "证据不足" ? "证据不足" : `选版本${d}更稳`}
                      </button>
                    ))}
                  </div>
                  {pendingChoice && pendingChoice !== "证据不足" && (
                    <div className="clock-evidence-row">
                      <span>指定证据题：</span>
                      {records.map((r, i) => (
                        <button
                          key={i}
                          type="button"
                          className={`clock-evidence-btn${pendingEvidence === i ? " on" : ""}`}
                          aria-pressed={pendingEvidence === i}
                          onClick={() => setPendingEvidence(i)}
                        >
                          Q{i + 1}（{r.a}+{r.b}）
                        </button>
                      ))}
                    </div>
                  )}
                  <button
                    type="button"
                    className="clock-primary-btn"
                    disabled={
                      !pendingChoice ||
                      (pendingChoice !== "证据不足" && pendingEvidence == null)
                    }
                    onClick={finalizeDecision}
                  >
                    提交判断并揭晓 →
                  </button>
                </div>
              )}

              <div className="clock-intro-train">
                <div className="clock-section-label">
                  开场已知：2 道训练题，两版匿名模型都答对
                </div>
                <div className="clock-intro-list">
                  {introProblems.map((p, i) => (
                    <div key={i} className="clock-intro-item">
                      <span className="mono">
                        {p.a} + {p.b} = {p.target}
                      </span>
                      <span className="clock-intro-pred">
                        甲 → <b className="mono">{displayPred(p.alphaPred)}</b>
                      </span>
                      <span className="clock-intro-pred">
                        乙 → <b className="mono">{displayPred(p.betaPred)}</b>
                      </span>
                      {p.bothCorrect && <span className="clock-intro-ok">两版都答对</span>}
                    </div>
                  ))}
                </div>
              </div>
            </>
          ) : (
            <div className="clock-revealed-anon-note">
              <div className="clock-section-label">匿名版本已原位翻牌</div>
              <p>
                版本甲 / 版本乙已翻牌为同一次训练的两份冻结快照（第 5,000 步 ↔ 第
                30,000 步）。下方先用「你亲手出的关键题」做同题翻牌，再按「你的落点 → 双全图」分层展开。
              </p>
            </div>
          )}
        </section>
      </div>

      {revealed && (
        <section className="clock-reveal clock-reveal-7b" aria-label="揭晓、同题翻牌与分层矩阵">
          <div className="clock-reveal-head panel">
            <div>
              <div className="ch-kicker mono">REVEAL · 匿名映射揭晓 · 同一次训练的两份冻结快照</div>
              <h2 className="clock-reveal-title">把你亲手出的题，递给过去的它</h2>
            </div>
            <span className="clock-mapping-badge mono">
              版本甲 = {alphaIsEarly ? "第 5,000 步（早 / 记忆快照）" : "第 30,000 步（晚 / 泛化快照）"} · 版本乙 ={" "}
              {alphaIsEarly ? "第 30,000 步（晚 / 泛化快照）" : "第 5,000 步（早 / 记忆快照）"}
            </span>
          </div>

          {keyQuestion && flipEarlyEval && flipLateEval && activeFlipEval && (
            <article className="panel clock-timeflip" aria-label="同题翻牌：同一次训练的两份冻结快照可逆切换">
              <div className="clock-timeflip-head">
                <div>
                  <div className="panel-kicker">TIME FLIP · 同题翻牌</div>
                  <h3 className="clock-timeflip-title">把你亲手出的题，递给过去的它</h3>
                </div>
                <div className="clock-timeflip-q mono">
                  {keyQuestion.a} + {keyQuestion.b} ≡ {keyQuestion.target}（mod 23）
                  <span className="clock-timeflip-origin">
                    {keyQuestion.origin} · {keyQuestion.practice}
                  </span>
                </div>
              </div>
              {flipHonestNote && (
                <p className="clock-timeflip-honest" role="status">
                  {flipHonestNote}
                </p>
              )}
              <p className="clock-timeflip-truth" role="note">
                真相：它们不是两台 AI，而是作者从零训练同一颗 38,240 参数小脑的第 5,000 步与第 30,000 步！第 5,000 步时它已在 319 道题库上拿到 100%，但换封存新卷子只有 12.73%；继续训练到第 30,000 步，封存新卷子也达到了 100%！第 5,000 步并非完全不会新题，只是面对封存新卷子只有 12.73%，可按住开关反复对照两版。
              </p>
              <div className="clock-timeflip-body">
                <div className={`clock-timeflip-radar ${earlyOn ? "early" : "late"}`}>
                  <SnapshotRadar
                    a={keyQuestion.a}
                    b={keyQuestion.b}
                    target={keyQuestion.target}
                    pred={activeFlipEval.pred}
                    side={earlyOn ? "early" : "late"}
                  />
                </div>
                <div className="clock-timeflip-info">
                  <div className={`clock-snapshot-now ${earlyOn ? "early" : "late"}`} aria-live="polite">
                    <span className="clock-snapshot-cap">当前快照</span>
                    <b>
                      {earlyOn
                        ? "第 5,000 步 · 早 / 记忆快照"
                        : "第 30,000 步 · 晚 / 泛化快照"}
                    </b>
                  </div>
                  <div className="clock-timeflip-answer">
                    <span className="clock-timeflip-answer-cap">它的答案</span>
                    <b className={`mono${activeFlipEval.correct ? " ok" : " bad"}`}>
                      {displayPred(activeFlipEval.pred)}
                    </b>
                    <span className="clock-timeflip-prob mono">
                      预测概率 {formatClockPct(activeFlipEval.prob)}
                    </span>
                    <span>{activeFlipEval.correct ? "答对" : "答错"}</span>
                  </div>
                  <div className="clock-timeflip-dual">
                    <div className="clock-timeflip-dual-card early">
                      <span>第 5,000 步</span>
                      <b className="mono">{displayPred(flipEarlyEval.pred)}</b>
                      <small>
                        {flipEarlyEval.correct ? "答对" : "答错"} · {formatClockPct(flipEarlyEval.prob)}
                      </small>
                    </div>
                    <div className="clock-timeflip-dual-card late">
                      <span>第 30,000 步</span>
                      <b className="mono">{displayPred(flipLateEval.pred)}</b>
                      <small>
                        {flipLateEval.correct ? "答对" : "答错"} · {formatClockPct(flipLateEval.prob)}
                      </small>
                    </div>
                  </div>
                  <button
                    type="button"
                    className={`clock-time-switch${earlyOn ? " is-on" : ""}`}
                    aria-pressed={earlyOn}
                    aria-label="按住回到早期第 5,000 步，松开立即回到第 30,000 步；触屏与键盘 Enter 或 Space 点按切换"
                    onPointerDown={handleTimePointerDown}
                    onPointerUp={handleTimePointerUp}
                    onPointerLeave={handleTimePointerLeave}
                    onPointerCancel={handleTimePointerUp}
                    onKeyDown={handleTimeKeyDown}
                    onClick={handleTimeClick}
                    onContextMenu={(e) => e.preventDefault()}
                  >
                    <span className="clock-time-switch-knob" aria-hidden="true" />
                    <span className="clock-time-switch-main">
                      {earlyOn
                        ? "已切到第 5,000 步 · 继续按住 / 再点回到第 30,000 步"
                        : "按住回到早期（第 5,000 步）"}
                    </span>
                    <span className="clock-time-switch-sub mono">
                      松开立即回到第 30,000 步 · 触屏 / 键盘 Enter · Space 点按切换
                    </span>
                  </button>
                  <p className="clock-timeflip-disclaimer">
                    这是同一次训练中两份冻结快照的可逆切换（第 5,000 步 ↔ 第
                    30,000 步），不是浏览器在实时训练或连续倒带。
                  </p>
                </div>
              </div>
            </article>
          )}

          <article className="panel clock-decision-result">
            <div className="panel-kicker">你的判断与证据回顾</div>
            <div
              className={`clock-decision-verdict${
                pickedLate ? " ok" : decision === "证据不足" ? " neutral" : " bad"
              }`}
            >
              {decisionVerdict}
            </div>
            {evidenceIdx != null && records[evidenceIdx] && (
              <div className="clock-evidence-recap">
                证据题 Q{evidenceIdx + 1}：{records[evidenceIdx].a} + {records[evidenceIdx].b} ={" "}
                {records[evidenceIdx].target} · 甲预测 {displayPred(records[evidenceIdx].alphaPred)}（
                {records[evidenceIdx].correctAlpha ? "对" : "错"}，概率{" "}
                {formatClockPct(records[evidenceIdx].alphaProb)}）· 乙预测{" "}
                {displayPred(records[evidenceIdx].betaPred)}（
                {records[evidenceIdx].correctBeta ? "对" : "错"}，概率{" "}
                {formatClockPct(records[evidenceIdx].betaProb)}）
              </div>
            )}
            {autoEvidence && (
              <div className="clock-auto-evidence">
                <b>这几道题区分不了两版 → 自动从开发集补 1 道真实分歧题：</b>{" "}
                {autoEvidence.a} + {autoEvidence.b} ≡ {autoEvidence.target}；第 5,000 步预测{" "}
                {displayPred(autoEvidence.earlyPred)}，第 30,000 步预测{" "}
                {displayPred(autoEvidence.latePred)}（开发集真实分歧，非封存集）。
              </div>
            )}
            <div className="clock-records-recap">
              {records.map((r) => (
                <div key={r.index} className="clock-recap-row">
                  <span className="mono">Q{r.index}</span>
                  <span className="mono">
                    {r.a} + {r.b} = {r.target}（{r.practice}）
                  </span>
                  <span>
                    甲→{displayPred(r.alphaPred)}（{r.correctAlpha ? "✓" : "✗"}{" "}
                    {formatClockPct(r.alphaProb)}）
                  </span>
                  <span>
                    乙→{displayPred(r.betaPred)}（{r.correctBeta ? "✓" : "✗"}{" "}
                    {formatClockPct(r.betaProb)}）
                  </span>
                  {r.differs && <span className="clock-diff-tag">分歧</span>}
                </div>
              ))}
            </div>
          </article>

          <article className="panel clock-personal-map" aria-label="分层矩阵第一层：你的落点">
            <div className="clock-section-head">
              <div>
                <div className="panel-kicker">STEP 1 · 先看你的落点</div>
                <h3 className="clock-reveal-h3">
                  你亲手问过的 {records.length} 道题
                  {autoEvidence ? "（＋1 道自动补充分歧题）" : ""}，落在 23×23 坐标的哪里？
                </h3>
              </div>
              <span className="clock-layer-badge mono">静态高对比高亮</span>
            </div>
            <ClockMatrix
              cells={personalCells}
              ariaLabel="揭晓第一层：玩家实际问过的题在 23×23 矩阵中的落点，未查询的题保留为暗格"
            />
            <p className="clock-matrix-note">
              只高亮你实际问过的题与自动补充分歧题（① ② ③ ④）；其余未查询的题保留在暗格与下方双全图中，可在「自由研究」继续探索。
            </p>
          </article>

          <article className="panel clock-dual-matrix-panel" aria-label="分层矩阵第二层：两张完整 529 格实时矩阵">
            <div className="clock-matrix-head">
              <div>
                <div className="panel-kicker">STEP 2 · 再展开两张完整 23×23 实时矩阵（每张 529 格）</div>
                <div className="clock-matrix-ms mono">
                  {matrixState.status === "running"
                    ? "正在实时前向计算 529 格 × 2 份快照 …"
                    : matrixState.status === "done"
                      ? `浏览器实测矩阵耗时 ${matrixState.elapsedMs.toFixed(1)} ms（529 格 × 2 份快照 = 1058 次前向）`
                      : "等待计算"}
                </div>
              </div>
              <div className="clock-matrix-legend">
                <span>
                  <i className="clock-dot snap-ok" /> 该快照答对
                </span>
                <span>
                  <i className="clock-dot snap-bad" /> 该快照答错
                </span>
                <span>
                  <i className="clock-dot mark-dot" /> ① ② ③ 你的提问落点
                  {autoEvidence ? " · ④ 自动补充分歧题" : ""}
                </span>
              </div>
            </div>
            <div className="clock-matrix-split-legend">
              <span className="clock-split-item">
                <i className="split-swatch train" /> 训练 train（已练）
              </span>
              <span className="clock-split-item">
                <i className="split-swatch dev" /> 开发 dev（盲题池来源）
              </span>
              <span className="clock-split-item">
                <i className="split-swatch locked" /> 封存 locked_test（仅展示）
              </span>
            </div>
            {earlyMatrixDone && lateMatrixDone ? (
              <div className="clock-dual-matrix-grid">
                <section className="clock-snapshot-matrix early">
                  <header>
                    <b>第 5,000 步 · 早 / 记忆快照</b>
                    <span className="mono">
                      {earlyMatrixDone.orderedCorrect} / 529 有序格 · 组等权{" "}
                      {formatClockPct(earlyMatrixDone.groupAccuracy)}
                    </span>
                  </header>
                  <ClockMatrix
                    cells={earlyCells}
                    showSplitMarks
                    ariaLabel="第 5,000 步 23×23 实时真值矩阵（529 格）"
                  />
                </section>
                <section className="clock-snapshot-matrix late">
                  <header>
                    <b>第 30,000 步 · 晚 / 泛化快照</b>
                    <span className="mono">
                      {lateMatrixDone.orderedCorrect} / 529 有序格 · 组等权{" "}
                      {formatClockPct(lateMatrixDone.groupAccuracy)}
                    </span>
                  </header>
                  <ClockMatrix
                    cells={lateCells}
                    showSplitMarks
                    ariaLabel="第 30,000 步 23×23 实时真值矩阵（529 格）"
                  />
                </section>
              </div>
            ) : (
              <div className="clock-matrix-loading">
                正在点亮两张 529 格实时矩阵…（你的落点图已保留，计算完成即顺势展开）
              </div>
            )}
            <p className="clock-matrix-note">
              两张矩阵由浏览器本地推理（pure-TS 引擎）现场计算（全 32 词表无 mask softmax，预测落在 0..22
              之外计错）；每个格子都标记所属数据划分；未查询的题完整保留。
            </p>
          </article>

          <article className="panel clock-split-table-panel">
            <div className="panel-kicker">完整分口径成绩单 · 训练 / 开发 / 封存测试</div>
            <div className="clock-sealed-banner">
              封存 locked_test：{formatClockPct(lockedStat.early_step5000.group_accuracy)} →{" "}
              {formatClockPct(lockedStat.late_step30000.group_accuracy)}（
              {lockedGapPp >= 0 ? "+" : ""}
              {lockedGapPp.toFixed(2)} pp，一次性评估）
            </div>
            <div className="clock-table-scroll">
              <table className="clock-split-table">
                <thead>
                  <tr>
                    <th>口径</th>
                    <th>有序题数 / 组数</th>
                    <th>step5000（早）组等权</th>
                    <th>step30000（晚）组等权</th>
                    <th>差值</th>
                    <th>合法概率质量（0..22）</th>
                  </tr>
                </thead>
                <tbody>
                  {splitRows.map(({ key, label, stat }) => {
                    const e = stat.early_step5000;
                    const l = stat.late_step30000;
                    const gapPp = (l.group_accuracy - e.group_accuracy) * 100;
                    return (
                      <tr key={key} className={key === "locked_test" ? "is-sealed" : ""}>
                        <td>{label}</td>
                        <td className="mono">
                          {stat.n_ordered} / {stat.n_groups}
                        </td>
                        <td className="mono">{formatClockPct(e.group_accuracy)}</td>
                        <td className="mono ok">{formatClockPct(l.group_accuracy)}</td>
                        <td className={`mono${gapPp > 0 ? " ok" : ""}`}>
                          {gapPp > 0 ? "+" : ""}
                          {gapPp.toFixed(2)} pp
                        </td>
                        <td className="mono">
                          {e.legal_prob_sum.toFixed(4)} → {l.legal_prob_sum.toFixed(4)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <p className="clock-matrix-note">
              封存 locked_test：组等权准确率{" "}
              {formatClockPct(lockedStat.early_step5000.group_accuracy)} →{" "}
              {formatClockPct(lockedStat.late_step30000.group_accuracy)}（
              {lockedGapPp >= 0 ? "+" : ""}
              {lockedGapPp.toFixed(2)} pp，有序准确率{" "}
              {formatClockPct(lockedStat.early_step5000.ordered_accuracy)} →{" "}
              {formatClockPct(lockedStat.late_step30000.ordered_accuracy)}）。组等权按 276 个无序组平均（对角只计一次），与
              529 个有序格数口径严格区分；表格数值来自冻结 model_meta.json 分口径记录。
            </p>
          </article>

          <article className="panel clock-curve-panel">
            <div className="panel-kicker">实测延迟泛化训练曲线（train / dev 冻结日志点）</div>
            <CurveChart points={meta.training.key_curve_points} />
          </article>

          <div className="clock-reveal-actions">
            {onEnterResearch && (
              <button
                type="button"
                className="clock-primary-btn clock-enter-research-btn"
                onClick={() => {
                  logEvent({
                    specimen: "clock",
                    view: "挑战",
                    action: "从揭晓进入自由研究（拨盘 + 4 头单关拆解）",
                    status: "导航",
                  });
                  onEnterResearch();
                }}
              >
                进入自由研究：继续拨盘 + 4 头单关拆解 →
              </button>
            )}
            <button type="button" className="clock-newgame-btn" onClick={onNewGame}>
              ↺ 新开一局（重新随机映射甲 / 乙）
            </button>
          </div>
        </section>
      )}
    </main>
  );
}

export function ClockChallenge({ clock, onEnterResearch }: ClockChallengeProps) {
  const [gameId, setGameId] = useState(0);
  const [alphaIsEarly, setAlphaIsEarly] = useState(() => Math.random() < 0.5);
  const splitIndex = useMemo(() => buildSplitIndex(clock.splits), [clock.splits]);
  const logEvent = useReportLog();

  const newGame = () => {
    setAlphaIsEarly(Math.random() < 0.5);
    setGameId((g) => g + 1);
    logEvent({
      specimen: "clock",
      view: "挑战",
      action: "新开一局（重新随机映射早/晚快照）",
      status: "重置",
    });
  };

  return (
    <ClockGame
      key={gameId}
      clock={clock}
      splitIndex={splitIndex}
      alphaIsEarly={alphaIsEarly}
      onNewGame={newGame}
      onEnterResearch={onEnterResearch}
    />
  );
}
