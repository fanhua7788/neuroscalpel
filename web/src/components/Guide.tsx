import { useMemo, useState } from "react";
import type { ReactNode } from "react";

import type {
  ForwardOptions,
  ForwardResult,
  ModelMetaLike,
  NeuroScalpelEngine,
} from "../engine";
import type { ResultSummary } from "../lib/analysis";
import { attentionWeights, formatPct, summarize } from "../lib/analysis";
import type { RepeatPattern, SceneCase } from "../lib/scene";
import { findRepeatPattern } from "../lib/scene";
import type { TokenAppearance } from "../lib/tokens";
import { formatToken } from "../lib/tokens";
import { TokenStrip } from "./TokenStrip";
import { ProLab } from "./ProLab";
import { TokenFace } from "./TokenFace";

type Step = 1 | 2 | 3 | 4 | 5;
type PatchSel = "none" | "H0" | "H3" | "H0H3";
type TriedPatch = "H0" | "H3" | "H0H3";
type CompState = "normal" | "cut" | "active" | "moved";
type ConclusionTone = "ok" | "cut" | "patch";

interface ControlResult {
  base: ResultSummary;
  ablated: ResultSummary;
  targetTok: number;
}

interface GuideProps {
  engine: NeuroScalpelEngine;
  meta: ModelMetaLike;
  mainCase: SceneCase;
  controlCase: SceneCase;
  appearance: TokenAppearance;
  runForward: (tokens: readonly number[], options?: ForwardOptions) => ForwardResult;
  beginAction: () => void;
  finishAction: () => void;
}

const STEP_RAIL: Array<{ step: Step; label: string }> = [
  { step: 1, label: "1 猜一猜" },
  { step: 2, label: "2 关一个" },
  { step: 3, label: "3 关两个" },
  { step: 4, label: "4 换线索" },
  { step: 5, label: "5 总结" },
];

const STEP_QUESTIONS: Record<Step, { q: string; sub?: string }> = {
  1: {
    q: "先请你猜：AI 是怎么利用前文猜下一个图案的？",
    sub: "看一眼前 11 个图案 + [ ? ]，凭直觉猜一个图案。",
  },
  2: {
    q: "如果关掉这一个组件，AI 还能答对吗？",
    sub: "模型里有 8 个注意力头，可以从前文提取信息。我们先关掉其中一个（H3），看看答案会不会变。",
  },
  3: {
    q: "两个组件一起关掉会怎样？",
    sub: "同时关掉 H0 和 H3，再用一道固定顺序规律题做对照体检。",
  },
  4: {
    q: "独立实验：换掉线索后，把原脑子里的信号移过来能改写预测吗？",
    sub: "点击进入时会先显式复原完整模型，再并排对比两条只差 1 个图案的输入。",
  },
  5: {
    q: "这有什么用？",
  },
};

const COMP_STATE_LABEL: Record<CompState, string> = {
  normal: "工作正常",
  cut: "已关闭",
  active: "仍在工作",
  moved: "信号已移入",
};

const PATCH_HEADS: Record<PatchSel, Array<{ layer: number; head: number }>> = {
  none: [],
  H0: [{ layer: 1, head: 0 }],
  H3: [{ layer: 1, head: 3 }],
  H0H3: [
    { layer: 1, head: 0 },
    { layer: 1, head: 3 },
  ],
};

function ComponentRail({
  h3,
  h3Note,
  h0,
  h0Note,
}: {
  h3: CompState;
  h3Note: string;
  h0: CompState;
  h0Note: string;
}) {
  const cards: Array<{ name: string; state: CompState; note: string }> = [
    { name: "组件 H3", state: h3, note: h3Note },
    { name: "组件 H0", state: h0, note: h0Note },
  ];
  return (
    <div className="component-rail" aria-label="组件状态">
      {cards.map((c) => (
        <div key={c.name} className={`component-card state-${c.state}`}>
          <div className="comp-head">
            <span className="comp-led" aria-hidden="true" />
            <span className="comp-name">{c.name}</span>
            <span className="comp-state">{COMP_STATE_LABEL[c.state]}</span>
          </div>
          <div className="comp-note">{c.note}</div>
        </div>
      ))}
    </div>
  );
}

/** Minimal 2×4 head map highlighting where H3 and H0 sit among all 8 heads. */
function MiniHeadMap({ h3, h0 }: { h3: CompState; h0: CompState }) {
  const rows = [
    { label: "第 1 层", layer: 0 },
    { label: "第 2 层", layer: 1 },
  ];
  return (
    <div className="head-map" aria-label="8 个注意力头位置示意图">
      <div className="hm-title">8 个注意力头的位置（2 层 × 4 头）</div>
      <div className="hm-rows">
        {rows.map(({ label, layer }) => (
          <div key={layer} className="hm-row">
            <span className="hm-row-label">{label}</span>
            {[0, 1, 2, 3].map((head) => {
              const id = `L${layer}H${head}`;
              const isTarget = id === "L1H0" || id === "L1H3";
              const state = id === "L1H3" ? h3 : id === "L1H0" ? h0 : "normal";
              return (
                <span
                  key={id}
                  className={`hm-cell${isTarget ? " highlight" : ""} state-${state}`}
                >
                  H{head}
                </span>
              );
            })}
          </div>
        ))}
      </div>
      <div className="hm-legend">高亮：本次关注的 H3 与 H0（都在第 2 层）</div>
    </div>
  );
}

export function Guide({
  engine,
  meta,
  mainCase,
  controlCase,
  appearance,
  runForward,
  beginAction,
  finishAction,
}: GuideProps) {
  const [proView, setProView] = useState(false);
  const [step, setStep] = useState<Step>(1);

  const [baselineRes, setBaselineRes] = useState<ForwardResult>(() =>
    runForward(mainCase.tokens_clean),
  );
  const [step1Guessed, setStep1Guessed] = useState(false);
  const [step1GuessTok, setStep1GuessTok] = useState<number | null>(null);

  const [step2Guess, setStep2Guess] = useState<"yes" | "no" | null>(null);
  const [step2CutRes, setStep2CutRes] = useState<ForwardResult | null>(null);

  const [step3CutRes, setStep3CutRes] = useState<ForwardResult | null>(null);
  const [controlRes, setControlRes] = useState<ControlResult | null>(null);

  const [step4Started, setStep4Started] = useState(false);
  const [step4CleanRes, setStep4CleanRes] = useState<ForwardResult | null>(null);
  const [step4CorruptedRes, setStep4CorruptedRes] = useState<ForwardResult | null>(null);
  const [step4PatchSel, setStep4PatchSel] = useState<PatchSel>("none");
  const [step4Result, setStep4Result] = useState<ForwardResult | null>(null);
  const [step4Revealed, setStep4Revealed] = useState<Partial<Record<PatchSel, ResultSummary>>>({});
  const [step4Order, setStep4Order] = useState<TriedPatch[]>([]);
  const [step4Last, setStep4Last] = useState<TriedPatch | null>(null);

  const vocabSize = engine.config.vocab_size;

  const baselineSummary = useMemo(() => {
    return summarize(baselineRes, mainCase.pred_pos, mainCase.target_tok, vocabSize);
  }, [baselineRes, mainCase, vocabSize]);

  const repeat: RepeatPattern | null = useMemo(() => {
    return findRepeatPattern(mainCase.tokens_clean, mainCase.pred_pos);
  }, [mainCase]);

  const step2Summary = useMemo(() => {
    if (!step2CutRes) return null;
    return summarize(step2CutRes, mainCase.pred_pos, mainCase.target_tok, vocabSize);
  }, [step2CutRes, mainCase, vocabSize]);

  const step3Summary = useMemo(() => {
    if (!step3CutRes) return null;
    return summarize(step3CutRes, mainCase.pred_pos, mainCase.target_tok, vocabSize);
  }, [step3CutRes, mainCase, vocabSize]);

  const step4Summary = useMemo(() => {
    if (!step4Result) return null;
    return summarize(step4Result, mainCase.pred_pos, mainCase.target_tok, vocabSize);
  }, [step4Result, mainCase, vocabSize]);

  const step4CorruptedSummary = useMemo(() => {
    if (!step4CorruptedRes) return null;
    return summarize(
      step4CorruptedRes,
      mainCase.pred_pos,
      mainCase.target_tok,
      vocabSize,
    );
  }, [step4CorruptedRes, mainCase, vocabSize]);

  const step1ArcTop = useMemo(() => {
    const weights = attentionWeights(
      baselineRes,
      1,
      3,
      mainCase.pred_pos,
      mainCase.pred_pos,
    );
    const sorted = [...weights].sort((a, b) => b.weight - a.weight || a.pos - b.pos);
    return sorted[0] ?? null;
  }, [baselineRes, mainCase]);

  // ---- Step navigation ----
  // Switching steps / going back to redo keeps all recorded readings.
  const gotoStep = (target: Step) => {
    if (target === step) return;
    beginAction();
    setStep(target);
    finishAction();
  };

  // "再体验一次" clears all 4 recorded readings and starts from step 1.
  const restartAll = () => {
    beginAction();
    setStep1Guessed(false);
    setStep1GuessTok(null);
    setStep2Guess(null);
    setStep2CutRes(null);
    setStep3CutRes(null);
    setControlRes(null);
    setStep4Started(false);
    setStep4PatchSel("none");
    setStep4CleanRes(null);
    setStep4CorruptedRes(null);
    setStep4Result(null);
    setStep4Revealed({});
    setStep4Order([]);
    setStep4Last(null);
    setStep(1);
    finishAction();
  };

  // ---- Step 1 ----
  const revealStep1 = (guessTok: number | null) => {
    beginAction();
    const res = runForward(mainCase.tokens_clean);
    setBaselineRes(res);
    setStep1Guessed(true);
    setStep1GuessTok(guessTok);
    finishAction();
  };

  // ---- Step 2 ----
  const chooseStep2Guess = (guess: "yes" | "no") => {
    if (step2CutRes) return;
    beginAction();
    setStep2Guess(guess);
    finishAction();
  };

  const cutMainHead = () => {
    beginAction();
    const res = runForward(mainCase.tokens_clean, {
      zeroHeads: [{ layer: 1, head: 3 }],
    });
    setStep2CutRes(res);
    finishAction();
  };

  // ---- Step 3 ----
  const cutBothHeads = () => {
    beginAction();
    const res = runForward(mainCase.tokens_clean, {
      zeroHeads: [
        { layer: 1, head: 3 },
        { layer: 1, head: 0 },
      ],
    });
    setStep3CutRes(res);

    // Immediately run the fixed-order control check in the same live action.
    const cc = controlCase;
    const baseRes = runForward(cc.tokens_clean);
    const ablRes = runForward(cc.tokens_clean, {
      zeroHeads: [
        { layer: 1, head: 3 },
        { layer: 1, head: 0 },
      ],
    });
    setControlRes({
      base: summarize(baseRes, cc.pred_pos, cc.target_tok, vocabSize),
      ablated: summarize(ablRes, cc.pred_pos, cc.target_tok, vocabSize),
      targetTok: cc.target_tok,
    });
    finishAction();
  };

  // ---- Step 4 ----
  const startStep4 = () => {
    const m = mainCase;
    const corruptedTokens = m.tokens_corrupted;
    if (!corruptedTokens) return;
    beginAction();
    const cleanRes = runForward(m.tokens_clean); // explicit full-model restore
    const corrRes = runForward(corruptedTokens);
    setStep4CleanRes(cleanRes);
    setStep4CorruptedRes(corrRes);
    setStep4Result(corrRes);
    setStep4PatchSel("none");
    setStep4Started(true);
    finishAction();
  };

  const selectStep4Patch = (sel: PatchSel) => {
    if (!step4Started || !step4CleanRes) return;
    const m = mainCase;
    const corruptedTokens = m.tokens_corrupted;
    if (!corruptedTokens) return;
    beginAction();
    const res =
      sel === "none"
        ? runForward(corruptedTokens)
        : runForward(corruptedTokens, {
            patch: {
              pos: m.pred_pos,
              heads: PATCH_HEADS[sel],
              sourceHeads: step4CleanRes.heads,
            },
          });
    const sum = summarize(res, m.pred_pos, m.target_tok, vocabSize);
    setStep4PatchSel(sel);
    setStep4Result(res);
    if (sel === "none") {
      setStep4CorruptedRes(res);
    } else {
      setStep4Revealed((prev) => ({ ...prev, [sel]: sum }));
      setStep4Order((prev) => (prev.includes(sel) ? prev : [...prev, sel]));
      setStep4Last(sel);
    }
    finishAction();
  };

  const candidates = useMemo(() => {
    if (!baselineSummary) return [];
    return baselineSummary.top5
      .slice(0, 4)
      .map((e) => e.token)
      .sort((a, b) => a - b);
  }, [baselineSummary]);

  const m = mainCase;
  const cleanTokens = m.tokens_clean;
  const corruptedTokens = m.tokens_corrupted ?? m.tokens_clean;
  const predPos = m.pred_pos;
  const targetTok = m.target_tok;
  const changedPos = m.src_b_pos ?? 3;
  const tokens = (tok: number) => formatToken(tok, appearance);

  // ---- Recorded readings for the Step-5 summary ----
  const patchSelOrder: PatchSel[] = ["H0H3", "H3", "H0"];
  const patchTriedSel = patchSelOrder.find((s) => Boolean(step4Revealed[s])) ?? null;
  const patchTriedSummary = patchTriedSel ? step4Revealed[patchTriedSel] ?? null : null;
  const anyPatchTried = Boolean(patchTriedSel);
  const patchLabelMap: Record<PatchSel, string> = {
    none: "",
    H0: "只移入 H0",
    H3: "只移入 H3",
    H0H3: "同时移入 H0 与 H3",
  };
  const corruptedTop1Token = step4CorruptedSummary?.top1Token ?? null;
  const patchVerb =
    step4Summary && corruptedTop1Token !== null
      ? step4Summary.top1Token === corruptedTop1Token
        ? "仍选"
        : "改选"
      : "选";

  // ---- Per-step plain conclusions ----
  let conclusion = "";
  let conclusionTone: ConclusionTone = "ok";
  if (step === 1) {
    if (!step1Guessed) {
      conclusion = "先别偷看答案：凭你的直觉，猜一个你觉得最可能的图案。";
    } else if (step1ArcTop) {
      conclusion = `观察：H3 的注意力集中在前文的 ${tokens(
        cleanTokens[step1ArcTop.pos],
      )} 位置。下一步，用“关掉它”的干预来检验它是否影响预测。`;
    } else {
      conclusion =
        "观察：H3 的注意力集中在某几个前文图案上。下一步，用“关掉它”的干预来检验它是否影响预测。";
    }
  } else if (step === 2) {
    if (!step2Summary) {
      conclusion = "先猜一猜：只关掉 H3 一个组件，AI 还能答对吗？";
    } else {
      conclusion = "关掉这一个关键组件，AI 变犹豫了但还没答错——说明不是它独自在干活";
    }
  } else if (step === 3) {
    if (!step3Summary || !controlRes) {
      conclusion = "同时关掉 H0 和 H3，再用一道固定顺序规律题做对照体检。";
      conclusionTone = "cut";
    } else {
      conclusion = `在本次实验中，同时关掉 H0 和 H3 后复制题答错、固定顺序题仍答对（正确答案概率 ${formatPct(
        controlRes.ablated.targetProb,
      )}）—— 说明它们在这道复制题上改变了预测，同时保住了固定顺序题。`;
      conclusionTone = "cut";
    }
  } else if (step === 4) {
    if (!step4Started || !step4Summary) {
      conclusion = "接下来只改掉前文的一个图案，再看看能不能把原输入的内部信号移过来。";
      conclusionTone = "patch";
    } else if (step4PatchSel === "none") {
      conclusion = "换了线索后，AI 的预测跟着改了；下面试着把原输入产生的内部信号移过来。";
      conclusionTone = "patch";
    } else if (step4PatchSel === "H0H3") {
      conclusion = `同时移入 H0 与 H3 后，AI ${patchVerb} ${tokens(
        step4Summary.top1Token,
      )}（${formatPct(step4Summary.top1Prob)}），预测被改写回 ${tokens(targetTok)}。`;
      conclusionTone = "patch";
    } else {
      conclusion = `只移入 ${step4PatchSel}：目标概率为 ${formatPct(
        step4Summary.targetProb,
      )}，AI ${patchVerb} ${tokens(step4Summary.top1Token)}。`;
      conclusionTone = "patch";
    }
  } else {
    conclusion = "注意力显示模型看向哪里，改变内部信号能检验哪些组件影响了答案。";
  }

  const arcCaption =
    step === 1 && step1Guessed && step1ArcTop
      ? `H3 的注意力集中在前文的 ${tokens(cleanTokens[step1ArcTop.pos])} 位置（注意力 ${formatPct(
          step1ArcTop.weight,
        )}）`
      : null;

  // ---- Step 1 stage ----
  const step1Stage = (
    <>
      <TokenStrip
        cleanTokens={cleanTokens}
        predPos={predPos}
        appearance={appearance}
        repeat={repeat}
        showRepeatBrackets
        dimBackground
        attentionPrimary={step1Guessed ? baselineRes : null}
        headRef={step1Guessed ? { layer: 1, head: 3 } : null}
        arcSemantic="normal"
        arcAriaLabel="组件 H3 在预测位置的注意力弧线"
        headerLeft="看一眼前 11 个图案，下一个会是什么？"
        headerRight={arcCaption ?? "先选一个你猜的图案"}
      />

      <div className="guess-zone">
        <div className="guess-candidates" role="group" aria-label="猜测候选图案">
          {candidates.map((tok) => {
            const prob =
              baselineSummary.top5.find((e) => e.token === tok)?.prob ?? 0;
            const isAi = baselineSummary.top1Token === tok;
            const isUser = step1GuessTok === tok;
            const cls = [
              "cand-btn",
              step1Guessed && isAi ? "is-ai" : "",
              step1Guessed && isUser ? "is-user" : "",
            ]
              .filter(Boolean)
              .join(" ");
            return (
              <button
                key={tok}
                type="button"
                className={cls}
                disabled={step1Guessed}
                onClick={() => revealStep1(tok)}
                aria-pressed={isUser}
              >
                <TokenFace token={tok} appearance={appearance} size="lg" />
                {step1Guessed && (
                  <span className="cand-prob mono">
                    {formatPct(prob)}
                    {isAi ? " · AI 的选择" : ""}
                  </span>
                )}
              </button>
            );
          })}
        </div>
        {!step1Guessed && (
          <button type="button" className="btn-skip" onClick={() => revealStep1(null)}>
            跳过，直接看 AI 怎么猜
          </button>
        )}
      </div>

      {step1Guessed && (
        <div className="reveal-card" aria-live="polite">
          <div className="reveal-main">
            <span className="reveal-badge">AI 的答案</span>
            <span className="reveal-pick">
              <TokenFace token={baselineSummary.top1Token} appearance={appearance} size="md" />
            </span>
            <span className="reveal-pct mono">{formatPct(baselineSummary.targetProb)}</span>
            <span className="reveal-rank">第 {baselineSummary.targetRank} 名</span>
          </div>
          <div className="reveal-line">
            AI 也以 <b>{formatPct(baselineSummary.targetProb)}（第 {baselineSummary.targetRank} 名）</b>
            选出了正确答案：{tokens(baselineSummary.top1Token)}。
            {step1GuessTok == null
              ? " 你跳过了猜测，直接看了 AI 的答案。"
              : step1GuessTok === baselineSummary.top1Token
                ? " 你猜对了！"
                : ` 你选了 ${tokens(step1GuessTok)}，AI 选了 ${tokens(baselineSummary.top1Token)}。`}
          </div>
          <div className="mini-top5">
            <span className="mini-top5-label">AI 的前五名</span>
            {baselineSummary.top5.map((entry) => (
              <span
                key={entry.token}
                className={`mini-top5-item${entry.rank === 1 ? " top" : ""}`}
              >
                <span className="mini-rank">#{entry.rank}</span>
                {tokens(entry.token)}
                <b className="mono">{formatPct(entry.prob)}</b>
              </span>
            ))}
          </div>
        </div>
      )}
    </>
  );

  // ---- Step 2 stage ----
  const step2Stage = (
    <>
      <TokenStrip
        cleanTokens={cleanTokens}
        predPos={predPos}
        appearance={appearance}
        repeat={repeat}
        showRepeatBrackets
        dimBackground
        headerLeft="前 11 个图案 + [ ? ]"
        headerRight={step2Summary ? "已关掉组件 H3，看看变化" : "下一步：只关掉组件 H3"}
      />
      <div className="head-overview">
        <MiniHeadMap h3={step2Summary ? "cut" : "normal"} h0={step2Summary ? "active" : "normal"} />
        <ComponentRail
          h3={step2Summary ? "cut" : "normal"}
          h3Note={step2Summary ? "已不再参与本次预测" : "本次要关掉它"}
          h0={step2Summary ? "active" : "normal"}
          h0Note={step2Summary ? "没有被关掉" : "暂不关掉"}
        />
      </div>
      {!step2CutRes && (
        <div className="guess-inline">
          <span className="guess-inline-label">先猜一下（可选）：AI 还能答对吗？</span>
          <button
            type="button"
            className={`choice-btn${step2Guess === "yes" ? " on" : ""}`}
            onClick={() => chooseStep2Guess("yes")}
          >
            我猜还能答对
          </button>
          <button
            type="button"
            className={`choice-btn${step2Guess === "no" ? " on" : ""}`}
            onClick={() => chooseStep2Guess("no")}
          >
            我猜会答错
          </button>
        </div>
      )}
      {step2Summary && (
        <div className="result-card cut-soft" aria-live="polite">
          <div className="result-main">
            <span className="result-label">目标 {tokens(targetTok)}</span>
            <span className="prob-flow mono">
              <span className="prob-old">{formatPct(baselineSummary.targetProb)}</span>
              <span className="prob-arrow">→</span>
              <span className="prob-new">{formatPct(step2Summary.targetProb)}</span>
            </span>
            <span className="rank-still">仍是第 {step2Summary.targetRank} 名 · 依然答对</span>
          </div>
          <div className="result-sub">
            AI 仍然选了 {tokens(step2Summary.top1Token)}，但把握从{" "}
            {formatPct(baselineSummary.targetProb)} 掉到 {formatPct(step2Summary.targetProb)}（少了{" "}
            {((baselineSummary.targetProb - step2Summary.targetProb) * 100).toFixed(1)}{" "}
            个百分点）。
            {step2Guess === "yes"
              ? " 你的猜测：还能答对 —— 猜对了。"
              : step2Guess === "no"
                ? " 你的猜测：会答错 —— 这次猜错了。"
                : ""}
          </div>
        </div>
      )}
    </>
  );

  // ---- Step 3 stage ----
  const step3Stage = (
    <>
      <TokenStrip
        cleanTokens={cleanTokens}
        predPos={predPos}
        appearance={appearance}
        repeat={repeat}
        showRepeatBrackets
        dimBackground
        headerLeft="前 11 个图案 + [ ? ]"
        headerRight={step3Summary ? "两个组件都已关闭" : "下一步：同时关掉 H0 和 H3"}
      />
      <div className="head-overview">
        <MiniHeadMap
          h3={step3Summary ? "cut" : "normal"}
          h0={step3Summary ? "cut" : "normal"}
        />
        <ComponentRail
          h3={step3Summary ? "cut" : "normal"}
          h3Note={step3Summary ? "已不再参与本次预测" : "本次要关掉"}
          h0={step3Summary ? "cut" : "normal"}
          h0Note={step3Summary ? "已不再参与本次预测" : "本次要关掉"}
        />
      </div>

      {step3Summary && controlRes && (
        <div className="compare-block" aria-live="polite">
          <div className="compare-lead">
            我们是不是把整个 AI 剪傻了？换一道不靠复制、靠固定顺序规律的题做对照体检：
          </div>
          <div className="compare-prefix" aria-label="固定顺序题真实前缀末段">
            <span className="compare-prefix-label">固定顺序题真实前缀（末 8 位）→ ?</span>
            <span className="compare-prefix-tokens">
              {controlCase.tokens_clean
                .slice(0, controlCase.pred_pos + 1)
                .slice(-8)
                .map((tok, i) => (
                  <span key={i} className="compare-prefix-token">
                    <TokenFace token={tok} appearance={appearance} size="xs" />
                  </span>
                ))}
              <span className="compare-prefix-q">?</span>
            </span>
          </div>
          <div className="compare-grid">
            <div className="compare-card bad">
              <div className="cc-head">复制题</div>
              <div className="cc-main">
                <span>目标 {tokens(targetTok)}</span>
                <span className="prob-flow mono">
                  <span className="prob-old">{formatPct(baselineSummary.targetProb)}</span>
                  <span className="prob-arrow">→</span>
                  <span className="prob-new">{formatPct(step3Summary.targetProb)}</span>
                </span>
              </div>
              <div className="cc-verdict">答错 · 第 {step3Summary.targetRank} 名</div>
              <div className="cc-note">
                AI 改选 {tokens(step3Summary.top1Token)}（{formatPct(step3Summary.top1Prob)}），目标{" "}
                {tokens(targetTok)} 只剩 {formatPct(step3Summary.targetProb)}。
              </div>
            </div>
            <div className="compare-card ok">
              <div className="cc-head">固定顺序题（对照）</div>
              <div className="cc-main">
                <span>目标 {tokens(controlRes.targetTok)}</span>
                <span className="prob-flow mono">
                  <span className="prob-old">{formatPct(controlRes.base.targetProb)}</span>
                  <span className="prob-arrow">→</span>
                  <span className="prob-ok">{formatPct(controlRes.ablated.targetProb)}</span>
                </span>
              </div>
              <div className="cc-verdict">
                这道题仍答对 · 第 {controlRes.ablated.targetRank} 名
              </div>
              <div className="cc-note">
                模型给正确答案的概率为 {formatPct(controlRes.ablated.targetProb)}
                （这是单题概率，不是准确率）。
              </div>
            </div>
          </div>
          <div className="compare-concl">
            在本次实验中，同组关掉 H0+H3 后：复制题答错，而固定顺序题仍答对（模型给正确答案的概率为{" "}
            {formatPct(controlRes.ablated.targetProb)}）—— 说明这两个头在这道复制题上改变了预测，同时保住了固定顺序题。
          </div>
        </div>
      )}
    </>
  );

  // ---- Step 4 stage ----
  const step4Stage = !step4Started ? (
    <TokenStrip
      cleanTokens={cleanTokens}
      predPos={predPos}
      appearance={appearance}
      repeat={repeat}
      showRepeatBrackets
      dimBackground
      headerLeft="原输入：前 11 个图案 + [ ? ]"
      headerRight="点击下方主按钮开始独立实验"
    />
  ) : (
    <>
      <div className="restore-banner" aria-live="polite">
        <span className="restore-check">✓</span>
        已复原完整模型：组件 H3 和 H0 都恢复工作（没有关闭任何组件）
      </div>
      <TokenStrip
        cleanTokens={cleanTokens}
        corruptedTokens={corruptedTokens}
        predPos={predPos}
        appearance={appearance}
        repeat={repeat}
        changedPos={changedPos}
        showRepeatBrackets
        dimBackground
        headerLeft="只改掉前文里的 1 个图案，其余完全相同"
        headerRight="并排比较：原来的输入 vs 换了线索的输入"
      />
      <div className="head-overview step4-heads">
        <MiniHeadMap
          h3={step4PatchSel === "H3" || step4PatchSel === "H0H3" ? "moved" : "normal"}
          h0={step4PatchSel === "H0" || step4PatchSel === "H0H3" ? "moved" : "normal"}
        />
        <ComponentRail
          h3={step4PatchSel === "H3" || step4PatchSel === "H0H3" ? "moved" : "normal"}
          h3Note={
            step4PatchSel === "H3" || step4PatchSel === "H0H3"
              ? "已移入原输入的内部信号"
              : "已复原 · 尚未移入"
          }
          h0={step4PatchSel === "H0" || step4PatchSel === "H0H3" ? "moved" : "normal"}
          h0Note={
            step4PatchSel === "H0" || step4PatchSel === "H0H3"
              ? "已移入原输入的内部信号"
              : "已复原 · 尚未移入"
          }
        />
      </div>
      {step4Summary && (
        <div
          className={`result-card ${
            step4PatchSel === "H0H3" ? "patch-ok" : step4PatchSel === "none" ? "" : "patch"
          }`}
          aria-live="polite"
        >
          {step4PatchSel === "none" ? (
            <>
              <div className="result-main">
                <span className="result-label">AI 改猜</span>
                <span className="reveal-pick">
                  <TokenFace token={step4Summary.top1Token} appearance={appearance} size="md" />
                </span>
                <span className="prob-new">{formatPct(step4Summary.top1Prob)}</span>
                <span className="rank-still">对新题目本身是合理的</span>
              </div>
              <div className="result-sub">
                输入变了，AI 改猜新图案 {tokens(step4Summary.top1Token)}（
                {formatPct(step4Summary.top1Prob)}）对新题目本身是合理的；原本的目标{" "}
                {tokens(targetTok)} 只剩 {formatPct(step4Summary.targetProb)}（第{" "}
                {step4Summary.targetRank} 名）。
              </div>
            </>
          ) : step4PatchSel === "H0H3" ? (
            <>
              <div className="result-main">
                <span className="result-label">AI 的预测被改写回</span>
                <span className="reveal-pick">
                  <TokenFace token={step4Summary.top1Token} appearance={appearance} size="md" />
                </span>
                <span className="prob-new">{formatPct(step4Summary.top1Prob)}</span>
                <span className="rank-still">第 {step4Summary.targetRank} 名</span>
              </div>
              <div className="result-sub">
                同时移入 H0 与 H3 的内部信号后，AI {patchVerb}{" "}
                {tokens(step4Summary.top1Token)}（{formatPct(step4Summary.top1Prob)}），预测被改写回{" "}
                {tokens(targetTok)}。
              </div>
            </>
          ) : (
            <>
              <div className="result-main">
                <span className="result-label">只移入 {step4PatchSel}</span>
                <span className="prob-new">{formatPct(step4Summary.targetProb)}</span>
                <span className="rank-still">
                  目标 {tokens(targetTok)} · 第 {step4Summary.targetRank} 名
                </span>
              </div>
              <div className="result-sub">
                目标 {tokens(targetTok)} 的概率回到 {formatPct(step4Summary.targetProb)}；AI{" "}
                {patchVerb} {tokens(step4Summary.top1Token)}（{formatPct(step4Summary.top1Prob)}）。
              </div>
            </>
          )}
        </div>
      )}
      <div className="patch-compare">
        <div className="patch-caption">试着把原输入里的内部信号移过来，看预测会不会被改写：</div>
        <div className="patch-btns" role="group" aria-label="移入信号对比">
          <button
            type="button"
            className={`swap-btn${step4PatchSel === "H0" ? " on" : ""}`}
            aria-pressed={step4PatchSel === "H0"}
            onClick={() => selectStep4Patch("H0")}
          >
            <span>只移入 H0</span>
            {step4Revealed.H0 && (
              <b className="mono">{formatPct(step4Revealed.H0.targetProb)}</b>
            )}
          </button>
          <button
            type="button"
            className={`swap-btn${step4PatchSel === "H3" ? " on" : ""}`}
            aria-pressed={step4PatchSel === "H3"}
            onClick={() => selectStep4Patch("H3")}
          >
            <span>只移入 H3</span>
            {step4Revealed.H3 && (
              <b className="mono">{formatPct(step4Revealed.H3.targetProb)}</b>
            )}
          </button>
          <button
            type="button"
            className={`swap-btn joint${step4PatchSel === "H0H3" ? " on" : ""}`}
            aria-pressed={step4PatchSel === "H0H3"}
            onClick={() => selectStep4Patch("H0H3")}
          >
            <span>⚡ 同时移入 H0 与 H3</span>
            {step4Revealed.H0H3 && (
              <b className="mono">{formatPct(step4Revealed.H0H3.targetProb)}</b>
            )}
          </button>
        </div>
        {step4PatchSel !== "none" && (
          <button
            type="button"
            className="link-btn"
            onClick={() => selectStep4Patch("none")}
          >
            ↺ 看回换了线索后的原始结果
          </button>
        )}
      </div>
    </>
  );

  // ---- Step 5 stage ----
  const patchSummaryVerb =
    patchTriedSummary && corruptedTop1Token !== null
      ? patchTriedSummary.top1Token === corruptedTop1Token
        ? "仍选"
        : "改选"
      : "选";
  const step5Stage = (
    <div className="summary-stage">
      <div className="summary-intro">
        <div className="sig-line">
          <span className="sig-num mono">01</span>
          <p>
            这是前沿「AI 机制可解释性」的入门实验：帮学习者和研究者亲手区分
            <b>「看着哪里」</b>与<b>「哪些组件在影响答案」</b>。
          </p>
        </div>
        <div className="sig-line">
          <span className="sig-num mono">02</span>
          <p>
            它让模型内部冗余与因果验证变成可以亲手做的实验，而不是只看静态热图猜原理。
          </p>
        </div>
      </div>

      <div className="summary-label">你本次体验的 4 项真实读数</div>
      <div className="summary-grid">
        <div className={`summary-card${step2Summary ? " done" : " missing"}`}>
          <div className="sum-head">
            <span className="sum-idx mono">1</span>
            <span className="sum-title">单关 H3</span>
            {step2Summary ? (
              <span className="sum-check">已完成</span>
            ) : (
              <span className="sum-miss">未尝试</span>
            )}
          </div>
          {step2Summary ? (
            <>
              <div className="sum-big mono">
                {formatPct(baselineSummary.targetProb)} → {formatPct(step2Summary.targetProb)}
              </div>
              <div className="sum-sub">
                目标 {tokens(targetTok)} · 仍是第 {step2Summary.targetRank} 名（答对）
              </div>
            </>
          ) : (
            <div className="sum-empty">
              <span className="sum-empty-text">未尝试</span>
              <button type="button" className="go-redo" onClick={() => gotoStep(2)}>
                去补做
              </button>
            </div>
          )}
        </div>

        <div className={`summary-card${step3Summary ? " done" : " missing"}`}>
          <div className="sum-head">
            <span className="sum-idx mono">2</span>
            <span className="sum-title">双关 H0+H3</span>
            {step3Summary ? (
              <span className="sum-check">已完成</span>
            ) : (
              <span className="sum-miss">未尝试</span>
            )}
          </div>
          {step3Summary ? (
            <>
              <div className="sum-big mono">
                {formatPct(baselineSummary.targetProb)} → {formatPct(step3Summary.targetProb)}
              </div>
              <div className="sum-sub">
                目标 {tokens(targetTok)} · 第 {step3Summary.targetRank} 名（答错）
              </div>
            </>
          ) : (
            <div className="sum-empty">
              <span className="sum-empty-text">未尝试</span>
              <button type="button" className="go-redo" onClick={() => gotoStep(3)}>
                去补做
              </button>
            </div>
          )}
        </div>

        <div className={`summary-card${controlRes ? " done" : " missing"}`}>
          <div className="sum-head">
            <span className="sum-idx mono">3</span>
            <span className="sum-title">固定顺序对照</span>
            {controlRes ? (
              <span className="sum-check">已完成</span>
            ) : (
              <span className="sum-miss">未尝试</span>
            )}
          </div>
          {controlRes ? (
            <>
              <div className="sum-big mono">
                {formatPct(controlRes.base.targetProb)} → {formatPct(controlRes.ablated.targetProb)}
              </div>
              <div className="sum-sub">
                这道题仍答对，模型给正确答案的概率为{" "}
                {formatPct(controlRes.ablated.targetProb)}（单题概率，不是准确率）
              </div>
            </>
          ) : (
            <div className="sum-empty">
              <span className="sum-empty-text">未尝试</span>
              <button type="button" className="go-redo" onClick={() => gotoStep(3)}>
                去补做
              </button>
            </div>
          )}
        </div>

        <div className={`summary-card${step4Order.length > 0 ? " done" : " missing"}`}>
          <div className="sum-head">
            <span className="sum-idx mono">4</span>
            <span className="sum-title">激活移植</span>
            {step4Order.length > 0 ? (
              <span className="sum-check">已完成</span>
            ) : (
              <span className="sum-miss">未尝试</span>
            )}
          </div>
          {step4Order.length > 0 ? (
            <div className="sum-patch-list">
              {step4Order.map((sel) => {
                const s = step4Revealed[sel];
                if (!s) return null;
                const isLast = step4Last === sel;
                return (
                  <div
                    key={sel}
                    className={`sum-patch-item${isLast ? " is-last" : ""}`}
                  >
                    <div className="sum-patch-line">
                      <span className="sum-patch-name">{patchLabelMap[sel]}</span>
                      {isLast && <span className="sum-last-tag">最后一次</span>}
                    </div>
                    <div className="sum-patch-vals mono">
                      目标 {formatPct(s.targetProb)} · AI {s.top1Token === corruptedTop1Token ? "仍选" : "改选"}{" "}
                      {tokens(s.top1Token)}（{formatPct(s.top1Prob)}）
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="sum-empty">
              <span className="sum-empty-text">未尝试</span>
              <button type="button" className="go-redo" onClick={() => gotoStep(4)}>
                去补做
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );

  const stageByStep = {
    1: step1Stage,
    2: step2Stage,
    3: step3Stage,
    4: step4Stage,
    5: step5Stage,
  }[step];

  // ---- Primary action button for each step ----
  let primaryButton: ReactNode = null;
  if (step === 1 && step1Guessed) {
    primaryButton = (
      <button type="button" className="btn-main" onClick={() => gotoStep(2)}>
        下一步：关掉一个组件会怎样？ →
      </button>
    );
  } else if (step === 1) {
    primaryButton = (
      <span className="footer-hint">选一个候选图案，或点上方“跳过”直接看 AI 怎么猜</span>
    );
  } else if (step === 2) {
    primaryButton = step2Summary ? (
      <button type="button" className="btn-main" onClick={() => gotoStep(3)}>
        下一步：两个组件一起关掉会怎样？ →
      </button>
    ) : (
      <button type="button" className="btn-main cut" onClick={cutMainHead}>
        ✂ 关掉组件 H3
      </button>
    );
  } else if (step === 3) {
    primaryButton = step3Summary ? (
      <button type="button" className="btn-main" onClick={() => gotoStep(4)}>
        下一步：换掉线索做独立实验 →
      </button>
    ) : (
      <button type="button" className="btn-main cut" onClick={cutBothHeads}>
        ✂ 同时关掉 H0 和 H3
      </button>
    );
  } else if (step === 4) {
    if (!step4Started) {
      primaryButton = (
        <button type="button" className="btn-main patch" onClick={startStep4}>
          ▶ 进入独立实验（先复原完整模型）
        </button>
      );
    } else if (!anyPatchTried) {
      primaryButton = (
        <span className="footer-hint">
          在下方「移入信号对比」里选一个移植组合试试（推荐同时移入 H0 与 H3）。
        </span>
      );
    } else {
      primaryButton = (
        <button type="button" className="btn-main" onClick={() => gotoStep(5)}>
          下一步：看本次实验总结 →
        </button>
      );
    }
  } else {
    primaryButton = (
      <button type="button" className="btn-main" onClick={restartAll}>
        ↺ 再体验一次（清空 4 项记录）
      </button>
    );
  }

  const question = STEP_QUESTIONS[step];

  return (
    <div className="guide-shell">
      <div className="guide-bar">
        <p className="hero-position">
          <b>NeuroScalpel · AI 记忆解剖台</b>
          <span className="hero-dash"> —— </span>
          亲手拆开一颗迷你 AI 大脑，看它如何利用前文规律猜下一个图案
          <span className="hero-note">（所有概率由真实模型在浏览器实时算出）</span>
        </p>
        <div className="seg guide-mode-toggle" role="group" aria-label="引导模式切换">
          <button
            type="button"
            className={!proView ? "seg-btn on" : "seg-btn"}
            aria-pressed={!proView}
            onClick={() => setProView(false)}
          >
            🎓 五步引导
          </button>
          <button
            type="button"
            className={proView ? "seg-btn on" : "seg-btn"}
            aria-pressed={proView}
            onClick={() => setProView(true)}
            title="展开专业视图（完整电路、全头注意力、技术标注）"
          >
            🔬 专业视图
          </button>
        </div>
      </div>

      {proView ? (
        <ProLab
          engine={engine}
          mainCase={m}
          appearance={appearance}
          meta={meta}
          repeat={repeat}
          baselineSummary={baselineSummary}
          runForward={runForward}
          beginAction={beginAction}
          finishAction={finishAction}
        />
      ) : (
        <main className="novice-wrap">
          <nav className="progress-rail" aria-label="五步引导进度">
            {STEP_RAIL.map((s) => (
              <button
                key={s.step}
                type="button"
                className={`rail-step${s.step === step ? " active" : ""}`}
                aria-current={s.step === step ? "step" : undefined}
                onClick={() => gotoStep(s.step)}
              >
                {s.label}
              </button>
            ))}
          </nav>

          <section className={`story-card step-${step}`} aria-labelledby="story-question">
            <header className="story-header">
              <div className="story-step-meta">
                第 {step} 步 / 5
                {step === 4 && step4Started && (
                  <span className="story-flag">已复原完整模型</span>
                )}
              </div>
              <h1 id="story-question" className="story-question">
                {question.q}
              </h1>
              {question.sub && <p className="story-sub">{question.sub}</p>}
            </header>

            <div className="story-stage">{stageByStep}</div>

            <footer className="story-footer">
              <div className="story-primary">
                {primaryButton}
                {step === 4 && !anyPatchTried && (
                  <button
                    type="button"
                    className="skip-link"
                    onClick={() => gotoStep(5)}
                  >
                    跳过直接看总结 →
                  </button>
                )}
              </div>
              <div className={`conclusion tone-${conclusionTone}`} aria-live="polite">
                <span className="concl-mark">{step === 5 ? "带走一句话" : "一句话结论"}</span>
                <span className="concl-text">{conclusion}</span>
              </div>
            </footer>
          </section>
        </main>
      )}
    </div>
  );
}
