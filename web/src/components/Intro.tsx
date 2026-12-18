import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  KeyboardEvent as ReactKeyboardEvent,
  MouseEvent as ReactMouseEvent,
  PointerEvent as ReactPointerEvent,
} from "react";

import type { ForwardResult, HeadRef, NeuroScalpelEngine } from "../engine";
import { parseHeadLabel } from "../engine";
import { formatPct, summarize } from "../lib/analysis";
import { HEAD_LABELS, sortHeads } from "../lib/probes";
import { useReportLog } from "../lib/report";
import type { SceneCase } from "../lib/scene";
import { tokenMeta } from "../lib/tokens";
import { IconBolt, IconCircuit, IconDial } from "./Icons";

interface IntroProps {
  engine: NeuroScalpelEngine;
  mainCase: SceneCase;
  onEnterMemory: () => void;
  onEnterClock: () => void;
}

const APPLE = 12;
const PENGUIN = 24;
const BELL = 4;
const DEMO_HEAD = "L1H3";
const SECOND_HEAD = "L1H0";
const FIXED_ROWS: readonly number[] = [APPLE, PENGUIN, BELL];

// First-reveal three-beat transition: 220ms beam → 520ms bar flip → 780ms winner.
const BEAT_BEAM_MS = 220;
const BEAT_FLIP_MS = 520;
const BEAT_DONE_MS = 780;

type RevealStep = "idle" | "beam" | "flip" | "winner";
type Q2Choice = "keep" | "flip";

function prefersReducedMotion(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

function countParams(engine: NeuroScalpelEngine): number {
  const w = engine.weights;
  let n =
    w.tokenEmbed.length +
    w.posEmbed.length +
    w.lnFinalW.length +
    w.lnFinalB.length +
    w.lmHeadW.length +
    w.lmHeadB.length;
  for (const layer of w.layers) {
    n +=
      layer.wqW.length +
      layer.wqB.length +
      layer.wkW.length +
      layer.wkB.length +
      layer.wvW.length +
      layer.wvB.length +
      layer.woW.length +
      layer.woB.length +
      layer.lnAttnW.length +
      layer.lnAttnB.length +
      layer.lnFfW.length +
      layer.lnFfB.length +
      layer.ff1W.length +
      layer.ff1B.length +
      layer.ff2W.length +
      layer.ff2B.length;
  }
  return n;
}

export function Intro({ engine, mainCase, onEnterMemory, onEnterClock }: IntroProps) {
  const logEvent = useReportLog();
  const V = engine.config.vocab_size;
  const predPos = mainCase.pred_pos;
  const targetTok = mainCase.target_tok;
  const cleanTokens = mainCase.tokens_clean;
  const corruptedTokens = mainCase.tokens_corrupted ?? mainCase.tokens_clean;
  const rawChangedPos = mainCase.src_b_pos ?? 3;
  const changedIndex = Math.max(0, Math.min(rawChangedPos, predPos));

  const paramCount = useMemo(() => countParams(engine), [engine]);

  const cleanRes = useMemo(() => engine.forward(cleanTokens), [engine, cleanTokens]);
  const corruptedRes = useMemo(() => engine.forward(corruptedTokens), [engine, corruptedTokens]);

  const patchRes = useCallback(
    (heads: readonly string[]): ForwardResult => {
      if (heads.length === 0) return corruptedRes;
      const refs: HeadRef[] = heads.map((h) => parseHeadLabel(h));
      return engine.forward(corruptedTokens, {
        patch: { pos: predPos, heads: refs, sourceHeads: cleanRes.heads },
      });
    },
    [engine, corruptedTokens, predPos, cleanRes, corruptedRes],
  );

  const resH3 = useMemo(() => patchRes([DEMO_HEAD]), [patchRes]);
  const resH03 = useMemo(() => patchRes([SECOND_HEAD, DEMO_HEAD]), [patchRes]);
  const h3Sum = useMemo(
    () => summarize(resH3, predPos, targetTok, V),
    [resH3, predPos, targetTok, V],
  );
  const h03Sum = useMemo(
    () => summarize(resH03, predPos, targetTok, V),
    [resH03, predPos, targetTok, V],
  );

  const [seqOpen, setSeqOpen] = useState(false);
  const [h3On, setH3On] = useState(false);
  const h3OnRef = useRef(false);
  const [revealed, setRevealed] = useState(false);
  const revealedRef = useRef(false);
  const [revealStep, setRevealStep] = useState<RevealStep>("idle");
  const revealStepRef = useRef<RevealStep>("idle");
  const [q2Choice, setQ2Choice] = useState<Q2Choice | null>(null);
  const [freeHeads, setFreeHeads] = useState<string[]>([SECOND_HEAD, DEMO_HEAD]);
  const [freeOpen, setFreeOpen] = useState(false);

  const timersRef = useRef<number[]>([]);
  const holdMouseRef = useRef(false);
  const mouseDownAtRef = useRef(0);
  const mouseWasOnRef = useRef(false);
  const lastPointerTypeRef = useRef<string>("mouse");
  const lastKeyActivateRef = useRef(0);
  const revealLoggedRef = useRef(false);

  const clearRevealTimers = useCallback(() => {
    for (const id of timersRef.current) window.clearTimeout(id);
    timersRef.current = [];
  }, []);

  const logOutcome = useCallback(
    (action: string, params: Record<string, unknown>, res: ForwardResult, status: string) => {
      const sum = summarize(res, predPos, targetTok, V);
      logEvent({
        specimen: "intro",
        view: "开场实验",
        action,
        sample: mainCase.case_id,
        params,
        result: {
          top1Token: sum.top1Token,
          top1Prob: Number(sum.top1Prob.toFixed(6)),
          targetRank: sum.targetRank,
          targetProb: Number(sum.targetProb.toFixed(6)),
        },
        status,
      });
    },
    [V, logEvent, mainCase.case_id, predPos, targetTok],
  );

  const completeReveal = useCallback(
    (skipped: boolean) => {
      clearRevealTimers();
      revealStepRef.current = "idle";
      setRevealStep("idle");
      if (revealedRef.current) return;
      revealedRef.current = true;
      setRevealed(true);
      if (!revealLoggedRef.current) {
        revealLoggedRef.current = true;
        logOutcome(
          "按住接回精选信号线 L1H3（首次揭示）",
          { head: DEMO_HEAD, pred_pos: predPos, target_tok: targetTok, skipped },
          resH3,
          h3Sum.top1Token === PENGUIN ? "企鹅第1名" : "已现场重算",
        );
      }
    },
    [clearRevealTimers, h3Sum.top1Token, logOutcome, predPos, resH3, targetTok],
  );

  const startReveal = useCallback(() => {
    if (revealedRef.current || revealStepRef.current !== "idle") return;
    if (prefersReducedMotion()) {
      completeReveal(false);
      return;
    }
    revealStepRef.current = "beam";
    setRevealStep("beam");
    clearRevealTimers();
    timersRef.current.push(
      window.setTimeout(() => {
        if (revealStepRef.current !== "beam") return;
        revealStepRef.current = "flip";
        setRevealStep("flip");
      }, BEAT_BEAM_MS),
    );
    timersRef.current.push(
      window.setTimeout(() => {
        if (revealStepRef.current !== "flip") return;
        revealStepRef.current = "winner";
        setRevealStep("winner");
      }, BEAT_FLIP_MS),
    );
    timersRef.current.push(
      window.setTimeout(() => {
        if (revealStepRef.current !== "winner") return;
        completeReveal(false);
      }, BEAT_DONE_MS),
    );
  }, [clearRevealTimers, completeReveal]);

  const skipReveal = useCallback(() => {
    if (revealStepRef.current === "idle") return;
    completeReveal(true);
  }, [completeReveal]);

  const setH3 = useCallback((on: boolean) => {
    h3OnRef.current = on;
    setH3On(on);
  }, []);

  const releaseMouseHold = useCallback(
    (mode: "up" | "force" = "up") => {
      if (!holdMouseRef.current) return;
      holdMouseRef.current = false;
      const heldMs = performance.now() - mouseDownAtRef.current;
      const wasOn = mouseWasOnRef.current;
      if (mode === "up" && heldMs < 180) {
        // Normal mouse click (<180ms): treat as equivalent point-tap lock.
        // Keep H3 connected and let the 0.78s reveal finish; never cancelReveal().
        if (revealStepRef.current !== "idle") return;
        // A second quick click on an already-locked H3 toggles back to apple.
        if (wasOn) setH3(false);
        return;
      }
      // Long press (>=180ms), pointerleave, cancel or blur: snap back to apple
      // AND persist the reveal so the second-beat Q2 entry is always shown.
      completeReveal(true);
      setH3(false);
    },
    [completeReveal, setH3],
  );

  const toggleLock = useCallback(() => {
    if (revealStepRef.current !== "idle") {
      skipReveal();
      return;
    }
    if (h3OnRef.current) {
      setH3(false);
    } else {
      setH3(true);
      startReveal();
    }
  }, [setH3, skipReveal, startReveal]);

  const handleHoldPointerDown = (ev: ReactPointerEvent<HTMLButtonElement>) => {
    if (q2Choice) return;
    if (ev.pointerType === "mouse") {
      if (ev.button !== 0) return;
      lastPointerTypeRef.current = "mouse";
      if (revealStepRef.current !== "idle") {
        skipReveal();
        return;
      }
      mouseDownAtRef.current = performance.now();
      mouseWasOnRef.current = h3OnRef.current;
      holdMouseRef.current = true;
      if (!h3OnRef.current) setH3(true);
      startReveal();
    } else {
      lastPointerTypeRef.current = ev.pointerType;
    }
  };

  const handleHoldPointerUp = (ev: ReactPointerEvent<HTMLButtonElement>) => {
    if (ev.pointerType !== "mouse") return;
    releaseMouseHold("up");
  };

  const handleHoldPointerLeave = (ev: ReactPointerEvent<HTMLButtonElement>) => {
    if (ev.pointerType !== "mouse") return;
    releaseMouseHold("force");
  };

  const handleHoldPointerCancel = (ev: ReactPointerEvent<HTMLButtonElement>) => {
    if (ev.pointerType !== "mouse") return;
    releaseMouseHold("force");
  };

  const handleHoldKeyDown = (ev: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (ev.key !== " " && ev.key !== "Enter") return;
    ev.preventDefault();
    if (ev.repeat) return;
    if (q2Choice) return;
    lastKeyActivateRef.current = performance.now();
    toggleLock();
  };

  const handleHoldClick = (ev: ReactMouseEvent<HTMLButtonElement>) => {
    if (q2Choice) return;
    if (ev.detail === 0) {
      // Assistive-technology activation (keyboard Enter / Space is handled in keydown).
      if (lastKeyActivateRef.current > 0 && performance.now() - lastKeyActivateRef.current < 500) {
        return;
      }
      toggleLock();
      return;
    }
    if (lastPointerTypeRef.current === "mouse") return;
    // Touch / pen tap: equivalent lock / unlock toggle.
    toggleLock();
  };

  const handleStagePointerDown = (ev: ReactPointerEvent<HTMLElement>) => {
    if (revealStepRef.current === "idle") return;
    const target = ev.target as HTMLElement | null;
    if (target && typeof target.closest === "function" && target.closest(".intro7-hold")) return;
    skipReveal();
  };

  // Release a desktop mouse hold even if pointerup lands outside the button.
  useEffect(() => {
    const onWindowUp = () => releaseMouseHold("up");
    const onWindowForce = () => releaseMouseHold("force");
    window.addEventListener("pointerup", onWindowUp);
    window.addEventListener("pointercancel", onWindowForce);
    window.addEventListener("blur", onWindowForce);
    return () => {
      window.removeEventListener("pointerup", onWindowUp);
      window.removeEventListener("pointercancel", onWindowForce);
      window.removeEventListener("blur", onWindowForce);
    };
  }, [releaseMouseHold]);

  useEffect(() => () => clearRevealTimers(), [clearRevealTimers]);

  const q2Done = q2Choice !== null;

  const freeRes = useMemo(() => {
    if (!q2Done) return null;
    return patchRes(sortHeads(freeHeads));
  }, [q2Done, freeHeads, patchRes]);

  const displayRes = useMemo(() => {
    if (q2Done && freeRes) return freeRes;
    if (revealStep === "winner") return resH3;
    if (revealStep === "beam" || revealStep === "flip") return corruptedRes;
    if (h3On) return resH3;
    return corruptedRes;
  }, [q2Done, freeRes, revealStep, h3On, corruptedRes, resH3]);

  const displaySum = useMemo(
    () => summarize(displayRes, predPos, targetTok, V),
    [displayRes, predPos, targetTok, V],
  );

  const rowsRes = useMemo(() => {
    if (q2Done && freeRes) return freeRes;
    if (revealStep === "flip" || revealStep === "winner") return resH3;
    if (revealStep === "beam") return corruptedRes;
    if (revealed) return h3On ? resH3 : corruptedRes;
    return null;
  }, [q2Done, freeRes, revealStep, revealed, h3On, corruptedRes, resH3]);

  const rowsSum = useMemo(
    () => (rowsRes ? summarize(rowsRes, predPos, targetTok, V) : null),
    [rowsRes, predPos, targetTok, V],
  );

  const answerQ2 = (choice: Q2Choice) => {
    if (q2Choice) return;
    clearRevealTimers();
    revealStepRef.current = "idle";
    setRevealStep("idle");
    holdMouseRef.current = false;
    if (!revealedRef.current) {
      revealedRef.current = true;
      setRevealed(true);
    }
    setH3(false);
    setFreeHeads([SECOND_HEAD, DEMO_HEAD]);
    setFreeOpen(false);
    setQ2Choice(choice);
    const top = tokenMeta(h03Sum.top1Token);
    logOutcome(
      choice === "keep"
        ? "第 2 问押「留住企鹅」，接通 H0 + H3"
        : "第 2 问押「它会改口」，接通 H0 + H3",
      { choice, heads: [SECOND_HEAD, DEMO_HEAD], pred_pos: predPos, target_tok: targetTok },
      resH03,
      `全 32 类第 1 名 ${top.name} ${formatPct(h03Sum.top1Prob)}`,
    );
  };

  const toggleFreeHead = (head: string) => {
    const next = freeHeads.includes(head)
      ? freeHeads.filter((h) => h !== head)
      : sortHeads([...freeHeads, head]);
    setFreeHeads(next);
    const res = patchRes(next);
    const sum = summarize(res, predPos, targetTok, V);
    const top = tokenMeta(sum.top1Token);
    logEvent({
      specimen: "intro",
      view: "开场实验",
      action: "自由试线：切换接回的注意力头",
      sample: mainCase.case_id,
      params: { heads: next, pred_pos: predPos, target_tok: targetTok },
      result: {
        top1Token: sum.top1Token,
        top1Prob: Number(sum.top1Prob.toFixed(6)),
        targetRank: sum.targetRank,
        targetProb: Number(sum.targetProb.toFixed(6)),
      },
      status: next.length
        ? `全 32 类第 1 名 ${top.name} ${formatPct(sum.top1Prob)}`
        : "全部断开（基线）",
    });
  };

  const cleanPrefix = useMemo(() => cleanTokens.slice(0, predPos + 1), [cleanTokens, predPos]);
  const corruptedPrefix = useMemo(
    () => corruptedTokens.slice(0, predPos + 1),
    [corruptedTokens, predPos],
  );
  const motifStart = Math.max(0, Math.min(changedIndex - 2, predPos));
  const motifEnd = Math.min(predPos + 1, changedIndex + 1);
  const cleanMotif = cleanPrefix.slice(motifStart, motifEnd);
  const corrMotif = corruptedPrefix.slice(motifStart, motifEnd);

  const topMeta = tokenMeta(displaySum.top1Token);
  const h3TopMeta = tokenMeta(h3Sum.top1Token);
  const h03Top = tokenMeta(h03Sum.top1Token);
  const answerTone =
    displaySum.top1Token === PENGUIN
      ? "is-penguin"
      : displaySum.top1Token === BELL
        ? "is-bell"
        : displaySum.top1Token === APPLE
          ? "is-apple"
          : "is-other";
  const rowsVisible = rowsRes !== null && rowsSum !== null;
  const rowsTopMeta = rowsSum ? tokenMeta(rowsSum.top1Token) : null;
  const rowOffset = predPos * V;
  const sortedFreeHeads = sortHeads(freeHeads);
  const freeHeadsLabel = sortedFreeHeads.length
    ? sortedFreeHeads.join(" + ")
    : "未接回任何线（基线）";
  const isDefaultFreeCombo =
    sortedFreeHeads.length === 2 &&
    sortedFreeHeads[0] === SECOND_HEAD &&
    sortedFreeHeads[1] === DEMO_HEAD;

  return (
    <main className="intro-wrap intro7" data-beat={revealStep}>
      <header className="intro7-hero">
        <h1 className="intro7-title">
          AI 为什么会<span className="intro7-title-em">凭空输出没出现过的答案？</span>
        </h1>
        <p className="intro7-author">
          我从零训练了两颗极简小 AI，在浏览器里用简化符号任务做类比实验：观察局部内部信号如何改写输出，以及题库满分模型为何换新题失手。
        </p>
        <p className="intro7-tech mono">
          本关 {paramCount.toLocaleString("en-US")} 参数 · 简化符号序列类比实验 · 浏览器本地推理（非现实大模型事实性幻觉证明）
        </p>
      </header>

      <section
        className="intro7-stage"
        aria-label="按住接线实验主舞台"
        onPointerDown={handleStagePointerDown}
      >
        <div className="intro7-context">
          <span className="intro7-context-text">
            原来{" "}
            <b
              className="intro7-motif"
              aria-label={cleanMotif.map((t) => tokenMeta(t).name).join("、")}
            >
              {cleanMotif.map((t) => tokenMeta(t).emoji).join(" ")}
            </b>
            <span className="intro7-arrow" aria-hidden="true">
              →
            </span>
            现在{" "}
            <b
              className="intro7-motif is-new"
              aria-label={corrMotif.map((t) => tokenMeta(t).name).join("、")}
            >
              {corrMotif.map((t) => tokenMeta(t).emoji).join(" ")}
            </b>
          </span>
          <button
            type="button"
            className="intro7-capsule"
            aria-expanded={seqOpen}
            aria-controls="intro7-fullseq"
            onClick={() => setSeqOpen((v) => !v)}
          >
            {seqOpen ? "收起" : `展开 ${cleanPrefix.length} 位前文`}
          </button>
        </div>

        {seqOpen && (
          <div className="intro7-fullseq" id="intro7-fullseq">
            {[
              { label: "原来", tokens: cleanPrefix, tone: "clean" },
              { label: "现在", tokens: corruptedPrefix, tone: "corr" },
            ].map((row) => (
              <div key={row.label} className={`intro7-fullrow ${row.tone}`}>
                <span className="intro7-fullcap">{row.label}</span>
                <span className="intro7-fullchips">
                  {row.tokens.map((tok, i) => {
                    const meta = tokenMeta(tok);
                    const changed = i === changedIndex;
                    return (
                      <span
                        key={i}
                        className={`intro7-fullchip${changed ? " is-changed" : ""}`}
                        title={`第 ${i + 1} 位 ${meta.name}`}
                        aria-label={`第 ${i + 1} 位 ${meta.name}${changed ? "（被改掉的位置）" : ""}`}
                      >
                        {meta.emoji}
                      </span>
                    );
                  })}
                </span>
              </div>
            ))}
            <p className="intro7-fullnote">
              前 {cleanPrefix.length} 位已锁定，只改了第 {changedIndex + 1} 位；读数由浏览器引擎现场前向计算。
            </p>
          </div>
        )}

        <div className={`intro7-answer ${answerTone}`} aria-live="polite">
          <div className="intro7-answer-cap mono">
            {q2Done ? "当前接法 · 全 32 类第 1 名" : "现在 · 全 32 类第 1 名"}
          </div>
          <div className="intro7-answer-main">
            <span className="intro7-ans-emoji" aria-hidden="true">
              {topMeta.emoji}
            </span>
            <span className="intro7-ans-name">{topMeta.name}</span>
            <span className="intro7-ans-prob mono">{formatPct(displaySum.top1Prob)}</span>
          </div>
          <div className="intro7-answer-foot">
            <span className="intro7-rank-badge">第 1 名</span>
          </div>
        </div>

        {!q2Done && (
          <div
            className={`intro7-wire-zone${h3On ? " is-live" : ""}${
              revealStep !== "idle" ? " is-revealing" : ""
            }`}
          >
            <div className="intro7-wire" aria-hidden="true">
              <span className="intro7-wire-port">原输入 · {DEMO_HEAD}</span>
              <span className="intro7-wire-cable" />
              <span className="intro7-wire-port is-right">现在 · 预测位</span>
            </div>
            <button
              type="button"
              className={`intro7-hold${h3On ? " is-on" : ""}${
                revealStep !== "idle" ? " is-revealing" : ""
              }`}
              aria-pressed={h3On}
              aria-label={`按住接回精选演示头 ${DEMO_HEAD} 的信号线，松开看它变回去；触屏与键盘 Enter / Space 可点按锁定或松开`}
              onPointerDown={handleHoldPointerDown}
              onPointerUp={handleHoldPointerUp}
              onPointerLeave={handleHoldPointerLeave}
              onPointerCancel={handleHoldPointerCancel}
              onKeyDown={handleHoldKeyDown}
              onClick={handleHoldClick}
              onContextMenu={(ev) => ev.preventDefault()}
            >
              <span className="intro7-hold-progress" aria-hidden="true" />
              <span className="intro7-hold-label">
                <IconBolt className="intro7-hold-ico" aria-hidden="true" />
                {h3On && revealed
                  ? "信号已接回（H3），松开 / 再点一下看它变回去"
                  : "按住接回一条线（H3），松开看它变回去"}
              </span>
              <span className="intro7-hold-hint mono">
                触屏 / 键盘 Enter · Space：点按锁定或松开
              </span>
            </button>
          </div>
        )}

        {rowsVisible && rowsRes && rowsSum && rowsTopMeta && (
          <div className="intro7-compare" aria-label="固定三行同标尺真实概率对比">
            <div className="intro7-compare-head">
              <span className="intro7-compare-cap mono">固定三行 · 同一 0–100% 标尺</span>
              <span className="intro7-global-top1">
                全 32 类第 1 名：
                <b>
                  {rowsTopMeta.emoji} {rowsTopMeta.name}
                </b>
                <b className="mono">{formatPct(rowsSum.top1Prob)}</b>
              </span>
            </div>
            <div className="intro7-ruler" aria-hidden="true">
              <span />
              <span className="intro7-ruler-track">
                <i>0%</i>
                <i>50%</i>
                <i>100%</i>
              </span>
              <span />
            </div>
            {FIXED_ROWS.map((tok) => {
              const meta = tokenMeta(tok);
              const prob = rowsRes.probs[rowOffset + tok];
              const isTop = rowsSum.top1Token === tok;
              const width = Math.max(0, Math.min(100, prob * 100));
              return (
                <div
                  key={tok}
                  className={`intro7-row${isTop ? " is-top" : ""}`}
                  role="group"
                  aria-label={`${meta.name} ${formatPct(prob)}${isTop ? "，全 32 类第 1 名" : ""}`}
                >
                  <span className="intro7-row-label">
                    <span aria-hidden="true">{meta.emoji}</span>
                    <span>{meta.name}</span>
                    {isTop && <span className="intro7-row-crown">第 1 名</span>}
                  </span>
                  <span className="intro7-row-track" aria-hidden="true">
                    <span className="intro7-row-fill" style={{ width: `${width}%` }} />
                  </span>
                  <span className="intro7-row-pct mono">{formatPct(prob)}</span>
                </div>
              );
            })}
          </div>
        )}

        {revealed && !q2Done && (
          <div className="intro7-q2" role="group" aria-label="第二拍追问">
            <p className="intro7-point" role="note">
              整段前文没有 🐧，只接回一路旧信号却把它推上了第 1 名——这个简化实验展示了局部信号干预如何诱发意外输出，但它仅是类比观察，不能直接证明现实大模型的事实性幻觉机制。
            </p>
            {!h3On && (
              <p className="intro7-q2-reminder" role="status">
                刚才单接 H3 时，{h3TopMeta.emoji} {h3TopMeta.name}以{" "}
                {formatPct(h3Sum.top1Prob)} 排第一
              </p>
            )}
            <p className="intro7-q2-q">再接一路（H0），企鹅还排第一吗？</p>
            <div className="intro7-q2-actions">
              <button type="button" className="intro7-q2-btn" onClick={() => answerQ2("keep")}>
                留住企鹅
              </button>
              <button
                type="button"
                className="intro7-q2-btn flip"
                onClick={() => answerQ2("flip")}
              >
                它会改口
              </button>
            </div>
          </div>
        )}

        {q2Done && isDefaultFreeCombo && (
          <>
            <p className="intro7-q2-feedback" role="status">
              {q2Choice === "keep" ? "你押「留住企鹅」—— 它改口了：" : "你押「它会改口」—— 猜中了："}
              H0 + H3 同时接回后，全 32 类第 1 名是{" "}
              <b>
                {h03Top.emoji} {h03Top.name} {formatPct(h03Sum.top1Prob)}
              </b>
              。
            </p>
            <p className="intro7-closing" role="note">
              两路旧信号一起接回后，原目标重回 99.85%——在这颗小模型里，最终输出由多路内部信号共同作用决定。
            </p>
          </>
        )}

        {q2Done && (
          <div className="intro7-free">
            <button
              type="button"
              className="intro7-free-toggle"
              aria-expanded={freeOpen}
              aria-controls="intro7-free-heads"
              onClick={() => setFreeOpen((v) => !v)}
            >
              {freeOpen ? "收起 8 个头" : "换一根，我自己试"}
              <span className="intro7-free-toggle-sub">
                {freeOpen ? "L0H0..L1H3" : "展开全部 8 个头（L0H0..L1H3）"}
              </span>
            </button>
            {freeOpen && (
              <div
                id="intro7-free-heads"
                className="intro7-heads"
                role="group"
                aria-label="自由试线：选择要接回的注意力头（可多选）"
              >
                {HEAD_LABELS.map((h) => {
                  const on = freeHeads.includes(h);
                  return (
                    <button
                      key={h}
                      type="button"
                      className={`intro7-head${on ? " on" : ""}`}
                      aria-pressed={on}
                      onClick={() => toggleFreeHead(h)}
                    >
                      {h}
                    </button>
                  );
                })}
              </div>
            )}
            <p className="intro7-free-readout" role="status">
              当前接回：<b>{freeHeadsLabel}</b> · 全 32 类第 1 名：
              <b>
                {topMeta.emoji} {topMeta.name} {formatPct(displaySum.top1Prob)}
              </b>
            </p>
          </div>
        )}

        {q2Done && (
          <div className="intro7-pass">
            <button
              type="button"
              className="intro7-pass-btn memory"
              onClick={() => {
                logEvent({
                  specimen: "intro",
                  view: "开场实验",
                  action: "进入标本 I · 记忆脑",
                  status: "导航",
                });
                onEnterMemory();
              }}
            >
              <span className="intro7-pass-ico" aria-hidden="true">
                <IconCircuit />
              </span>{" "}
              进记忆手术台：只关复制，保住规则
            </button>
            <button
              type="button"
              className="intro7-pass-btn clock"
              onClick={() => {
                logEvent({
                  specimen: "intro",
                  view: "开场实验",
                  action: "进入标本 II · 时钟脑",
                  status: "导航",
                });
                onEnterClock();
              }}
            >
              <span className="intro7-pass-ico" aria-hidden="true">
                <IconDial />
              </span>{" "}
              考考满分生：练过的满分，新题还稳吗？
            </button>
          </div>
        )}
      </section>
    </main>
  );
}
