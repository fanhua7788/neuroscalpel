import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";

import type {
  ForwardOptions,
  ForwardResult,
  HeadRef,
  ModelMetaLike,
  NeuroScalpelEngine,
} from "../engine";
import { argmaxRow, parseHeadLabel } from "../engine";
import type { ResultSummary } from "../lib/analysis";
import { attentionWeights, formatPct, formatSignedPp, summarize } from "../lib/analysis";
import type { CasesFile, RepeatPattern } from "../lib/scene";
import { CONTROL_CASE_ID, MAIN_CASE_ID, findRepeatPattern, parseHeadId } from "../lib/scene";
import type {
  ControlCell,
  InductionCell,
  ProbeCell,
  ScanSummary,
} from "../lib/scanTypes";
import type { EvalProbesFile, OfficialTable } from "../lib/probes";
import {
  HEAD_LABELS,
  allSingleAndPairCombos,
  comboKey,
  formatCombo,
  getMarkovRule,
  sortHeads,
} from "../lib/probes";
import { ScanClient, nextScanRunId } from "../lib/scanClient";
import type { TokenAppearance } from "../lib/tokens";
import { formatToken } from "../lib/tokens";
import { useReportLog } from "../lib/report";
import { IconBolt, IconEye } from "./Icons";
import { ProbeStrip } from "./ProbeStrip";
import { TopKSpectrum } from "./TopKSpectrum";
import { ProbeScanGrid } from "./ProbeScanGrid";
import { TokenFace } from "./TokenFace";
import { ScrollSequence } from "./ScrollSequence";

interface ChallengeProps {
  engine: NeuroScalpelEngine;
  casesFile: CasesFile;
  probes: EvalProbesFile;
  meta: ModelMetaLike;
  appearance: TokenAppearance;
  runForward: (tokens: readonly number[], options?: ForwardOptions) => ForwardResult;
  onSendToResearch: (tokens: number[], predPos: number, label: string) => void;
}

interface Attempt {
  index: number;
  heads: string[];
  leftSum: ResultSummary;
  rightSum: ResultSummary;
  leftOk: boolean;
  rightOk: boolean;
  passed: boolean;
  reference?: boolean;
}

interface ComboEval {
  heads: string[];
  label: string;
  leftOk: boolean;
  rightOk: boolean;
  pass: boolean;
  leftTop1: number;
  leftTargetProb: number;
  leftRank: number;
  rightTop1: number;
  rightTargetProb: number;
  rightRank: number;
}

interface RevealState {
  status: "idle" | "running" | "done";
  progress: number;
  total: number;
  combos: ComboEval[];
}

interface ScanState {
  status: "idle" | "running" | "done" | "error";
  combo: string[];
  indCells: Array<InductionCell | null>;
  ctrlCells: Array<ControlCell | null>;
  summary: ScanSummary | null;
  error: string | null;
}

interface DetailState {
  track: "induction" | "control";
  probeIdx: number;
  combo: string[];
  cell: ProbeCell;
}

interface DuelScanState {
  status: "idle" | "running" | "done" | "error" | "cancelled";
  combo: string[];
  indCells: Array<InductionCell | null>;
  ctrlCells: Array<ControlCell | null>;
  summary: ScanSummary | null;
  error: string | null;
}

type DuelSlot = "A" | "B";
type RoundId = 1 | 2 | 3;

const MAX_ATTEMPTS = 3;
const MAX_SWITCHES = 2;
const N_PROBES = 50;
const DUEL_TOTAL = N_PROBES * 2;
const DUEL_LIGHT_INTERVAL_MS = 26;
const DUEL_A = ["L1H0", "L1H3"];
const DUEL_B = ["L1H1", "L1H3"];
const R3_CONTROL_ID = "start26_len24";
const R3_STEP_READ = 21;

function emptyCells<T>(n: number): Array<T | null> {
  return new Array<T | null>(n).fill(null);
}

function prefersReducedMotion(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

function comboHeadRefs(heads: readonly string[]): HeadRef[] {
  return heads.map((h) => parseHeadLabel(h));
}

function ChallengeError({ message }: { message: string }) {
  return (
    <main className="ch-wrap">
      <div className="panel loading-panel">
        <div className="loading-title">挑战关卡加载失败</div>
        <div className="loading-sub mono">{message}</div>
      </div>
    </main>
  );
}

/** Official full Stage-1 tables (read-only, embedded in eval_probes.json). */
function OfficialTables({ probes }: { probes: EvalProbesFile }) {
  const blocks: Array<{ key: string; title: string; table: OfficialTable }> = [
    {
      key: "test_ind_500",
      title: "test_ind · 500 条未见复制题（全部诱导复制点）",
      table: probes.official_full_tables.test_ind_500,
    },
    {
      key: "control_exhaustive_288",
      title: "control_exhaustive_288 · 288 条 32 环穷举对照（全部预测点）",
      table: probes.official_full_tables.control_exhaustive_288,
    },
  ];
  return (
    <div className="ch-official-body">
      {blocks.map(({ key, title, table }) => {
        const nPoints = table.n_copy_points ?? table.n_prediction_points ?? table.baseline.n ?? 0;
        const singleRows = Object.entries(table.zero_head_ablation);
        const jointRows = Object.entries(table.joint_ablation).filter(
          ([label]) => !(label in table.zero_head_ablation),
        );
        const baseTop1 = table.baseline.all?.top1 ?? table.baseline.top1_base ?? 0;
        const baseProb = table.baseline.all?.mean_prob ?? table.baseline.mean_prob_base ?? 0;
        return (
          <div className="ch-official-block" key={key}>
            <div className="ch-official-title">{title}</div>
            <div className="ch-official-meta mono">
              {table.source_file} · {table.n_sequences} 条序列 · {nPoints.toLocaleString("en-US")}{" "}
              个预测点 · 基线 Top-1 {formatPct(baseTop1)} · 基线平均目标概率 {formatPct(baseProb)}
            </div>
            <div className="ch-official-scroll">
              <table className="ch-official-table">
                <thead>
                  <tr>
                    <th>干预（z_h 零消融，b_O 保留）</th>
                    <th>Top-1 保持率</th>
                    <th>平均有符号跌幅</th>
                    <th>平均 |Δp|</th>
                    <th>|Δp|&gt;5pp 占比</th>
                  </tr>
                </thead>
                <tbody>
                  <tr className="is-base">
                    <td className="mono">baseline</td>
                    <td>{formatPct(baseTop1)}</td>
                    <td>—</td>
                    <td>—</td>
                    <td>—</td>
                  </tr>
                  {singleRows.map(([label, st]) => (
                    <tr key={`s-${label}`}>
                      <td className="mono">{label}</td>
                      <td>{formatPct(st.top1_ablated)}</td>
                      <td>{st.mean_signed_drop_pp.toFixed(2)} pp</td>
                      <td>{st.mean_abs_change_pp.toFixed(2)} pp</td>
                      <td>{formatPct(st.frac_gt_5pp)}</td>
                    </tr>
                  ))}
                  {jointRows.map(([label, st]) => (
                    <tr key={`j-${label}`}>
                      <td className="mono">{label}</td>
                      <td>{formatPct(st.top1_ablated)}</td>
                      <td>{st.mean_signed_drop_pp.toFixed(2)} pp</td>
                      <td>{st.mean_abs_change_pp.toFixed(2)} pp</td>
                      <td>{formatPct(st.frac_gt_5pp)}</td>
                    </tr>
                  ))}
                  <tr className="is-missing">
                    <td className="mono">L1H1+L1H3</td>
                    <td colSpan={4} className="ch-missing-note">
                      本方案暂无全量统计（仅参与「同一批 100 条样本复验」）
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        );
      })}
      <p className="ch-official-note">
        口径说明：项目全量基准由阶段一锁定权重在完整 500 条 test_ind 与 288 条穷举对照上统计；上方
        50+50 是 eval_probes.json 的固定种子抽样复验（每条复制题取 j=1 复制点，对照题按 32
        环规则逐位置判定），两者分母不同但方向一致。288 条对照是已知局部规则的穷举对照组，不是未见验证集。
      </p>
    </div>
  );
}

/** Modal: live recomputation of one real counterexample / clicked probe cell. */
function ProbeDetailModal({
  detail,
  probes,
  rule,
  engine,
  appearance,
  onClose,
}: {
  detail: DetailState;
  probes: EvalProbesFile;
  rule: number[];
  engine: NeuroScalpelEngine;
  appearance: TokenAppearance;
  onClose: () => void;
}) {
  const V = engine.config.vocab_size;
  const info = useMemo(() => {
    if (detail.track === "induction") {
      const probe = probes.induction_probes.find((p) => p.probe_idx === detail.probeIdx);
      if (!probe) return null;
      const pair = probe.j1_pair;
      return {
        tokens: pair.tokens_clean,
        predPos: pair.pred_pos,
        targetTok: pair.target_tok,
        note: `复制探针 #${probe.probe_idx + 1} · test_idx ${probe.test_idx} · j=1 复制点`,
        flippedPositions: [] as number[],
      };
    }
    const probe = probes.control_probes.find((p) => p.probe_idx === detail.probeIdx);
    if (!probe) return null;
    const cell = detail.cell as ControlCell;
    const lastPos = probe.tokens.length - 2;
    const predPos = cell.worstPos >= 0 && cell.worstPos <= lastPos ? cell.worstPos : lastPos;
    return {
      tokens: probe.tokens,
      predPos,
      targetTok: rule[probe.tokens[predPos]],
      note: `顺序探针 #${probe.probe_idx + 1} · ${probe.control_id} · 第 ${predPos + 1} 位预测点`,
      flippedPositions: cell.flippedPositions ?? [],
    };
  }, [detail, probes, rule]);

  const baseRes = useMemo(() => (info ? engine.forward(info.tokens) : null), [info, engine]);
  const afterRes = useMemo(
    () =>
      info
        ? engine.forward(info.tokens, { zeroHeads: detail.combo.map(parseHeadLabel) })
        : null,
    [info, engine, detail.combo],
  );

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  if (!info || !baseRes || !afterRes) return null;

  const baseSum = summarize(baseRes, info.predPos, info.targetTok, V);
  const afterSum = summarize(afterRes, info.predPos, info.targetTok, V);
  const topHead = detail.combo[0] ? parseHeadLabel(detail.combo[0]) : null;
  const stillCorrect = afterSum.top1Token === info.targetTok;

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        className="modal-panel ch-detail-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="ch-detail-title"
      >
        <div className="modal-head">
          <div>
            <div className="modal-kicker">COUNTEREXAMPLE DETAIL · 现场重算</div>
            <h2 id="ch-detail-title">反例详情 · 浏览器实时引擎重算</h2>
          </div>
          <button type="button" className="modal-close" onClick={onClose} aria-label="关闭反例详情">
            ×
          </button>
        </div>
        <div className="modal-body">
          <div className="ch-detail-meta mono">
            {info.note} · 方案 {formatCombo(detail.combo)} · 目标{" "}
            {formatToken(info.targetTok, appearance)}
          </div>
          <div className="panel ch-detail-strip">
            <ProbeStrip
              tokens={info.tokens}
              predPos={info.predPos}
              appearance={appearance}
              attention={afterRes}
              headRef={topHead}
              headLabel={detail.combo[0] ?? null}
              targetLabel="被预测位"
              arcPlaceholder={
                detail.combo[0] ? `${detail.combo[0]} 在该反例上的真实注意力光弧` : "无头可显示"
              }
              ariaLabel="反例输入序列"
            />
          </div>
          {info.flippedPositions.length > 0 && (
            <div className="ch-detail-flips">
              被改判的预测点：{info.flippedPositions.map((p) => `第 ${p + 1} 位`).join("、")}
            </div>
          )}
          <div className="ch-detail-compare">
            <div className="ch-detail-card">
              <div className="ch-detail-card-title">基线（完整模型）</div>
              <div className="ch-detail-pred">
                <span className="ch-detail-label">AI 选</span>
                <TokenFace token={baseSum.top1Token} appearance={appearance} size="sm" />
                <b className="mono">{formatPct(baseSum.top1Prob)}</b>
              </div>
              <div className="ch-detail-line">
                目标 {formatToken(info.targetTok, appearance)} 概率{" "}
                <b className="mono">{formatPct(baseSum.targetProb)}</b> · 第{" "}
                <b className="mono">{baseSum.targetRank}</b> 名
              </div>
            </div>
            <div className={`ch-detail-card${stillCorrect ? " warn" : " bad"}`}>
              <div className="ch-detail-card-title">关掉 {formatCombo(detail.combo)}</div>
              <div className="ch-detail-pred">
                <span className="ch-detail-label">AI 选</span>
                <TokenFace token={afterSum.top1Token} appearance={appearance} size="sm" />
                <b className="mono">{formatPct(afterSum.top1Prob)}</b>
              </div>
              <div className="ch-detail-line">
                目标 {formatToken(info.targetTok, appearance)} 概率{" "}
                <b className="mono">{formatPct(afterSum.targetProb)}</b> · 第{" "}
                <b className="mono">{afterSum.targetRank}</b> 名
              </div>
            </div>
          </div>
          <div className={`ch-detail-verdict${stillCorrect ? " warn" : " bad"}`}>
            {stillCorrect
              ? `方案在这道题上没起效：关闭 ${formatCombo(
                  detail.combo,
                )} 后模型仍然答对目标 ${formatToken(
                  info.targetTok,
                  appearance,
                )}（目标概率 ${formatPct(baseSum.targetProb)} → ${formatPct(
                  afterSum.targetProb,
                )}）。`
              : `方案改变了这道题的答案：原目标 ${formatToken(
                  info.targetTok,
                  appearance,
                )} 从 ${formatPct(baseSum.targetProb)}（第 ${baseSum.targetRank} 名）变为 ${formatPct(
                  afterSum.targetProb,
                )}（第 ${afterSum.targetRank} 名），AI 改选 ${formatToken(
                  afterSum.top1Token,
                  appearance,
                )}（${formatPct(afterSum.top1Prob)}）。`}
          </div>
          <p className="ch-detail-note">
            本页全部读数由浏览器本地推理（pure-TS 引擎）对当前冻结权重复算（与 PyTorch CPU FP32 对齐误差 &lt;
            1e-5），不是预填脚本数字。
          </p>
        </div>
      </div>
    </div>
  );
}

/** Click-to-view CT arc clue modal (mobile-friendly; no hover required). */
function ClueModal({
  head,
  onHeadChange,
  leftCase,
  rightCase,
  leftRes,
  rightRes,
  appearance,
  onClose,
}: {
  head: string;
  onHeadChange: (h: string) => void;
  leftCase: { tokens_clean: number[]; pred_pos: number; target_tok: number };
  rightCase: { tokens_clean: number[]; pred_pos: number; target_tok: number };
  leftRes: ForwardResult;
  rightRes: ForwardResult;
  appearance: TokenAppearance;
  onClose: () => void;
}) {
  const ref = parseHeadId(head);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const topRows = (res: ForwardResult, tokens: number[], predPos: number) => {
    return attentionWeights(res, ref.layer, ref.head, predPos, predPos)
      .sort((a, b) => b.weight - a.weight || a.pos - b.pos)
      .slice(0, 4);
  };
  const leftTop = topRows(leftRes, leftCase.tokens_clean, leftCase.pred_pos);
  const rightTop = topRows(rightRes, rightCase.tokens_clean, rightCase.pred_pos);

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="modal-panel ch-clue-panel" role="dialog" aria-modal="true" aria-labelledby="clue-title">
        <div className="modal-head">
          <div>
            <div className="modal-kicker">CT ARC CLUE · 点击查看真实注意力光弧</div>
            <h2 id="clue-title">CT 光弧线索 · {head}</h2>
          </div>
          <button type="button" className="modal-close" onClick={onClose} aria-label="关闭光弧线索">
            ×
          </button>
        </div>
        <div className="modal-body">
          <div className="clue-head-row">
            <span className="clue-head-label">选择要查看的注意力头：</span>
            <div className="clue-head-chips" role="group" aria-label="选择注意力头">
              {HEAD_LABELS.map((h) => (
                <button
                  key={h}
                  type="button"
                  className={`clue-head-chip mono${h === head ? " on" : ""}`}
                  aria-pressed={h === head}
                  onClick={() => onHeadChange(h)}
                >
                  {h}
                </button>
              ))}
            </div>
          </div>
          <p className="clue-note">
            光弧来自当前模型在预测位置的真实注意力权重（softmax 行和 = 1）；它只显示“看着哪里”，不直接说明“哪些组件在影响答案”。
          </p>
          <div className="clue-grid">
            <div className="clue-card">
              <div className="clue-card-title">复制题 · {head} 光弧与 Top-4 读点</div>
              <ProbeStrip
                tokens={leftCase.tokens_clean}
                predPos={leftCase.pred_pos}
                appearance={appearance}
                attention={leftRes}
                headRef={ref}
                headLabel={head}
                targetLabel="下一个"
                ariaLabel={`复制题 ${head} 注意力光弧`}
              />
              <div className="clue-top-list">
                {leftTop.map((w) => (
                  <span key={w.pos} className="clue-top-item mono">
                    pos {w.pos + 1} {formatToken(leftCase.tokens_clean[w.pos], appearance)} ·{" "}
                    {formatPct(w.weight)}
                  </span>
                ))}
              </div>
            </div>
            <div className="clue-card">
              <div className="clue-card-title">顺序题 · {head} 光弧与 Top-4 读点</div>
              <ProbeStrip
                tokens={rightCase.tokens_clean}
                predPos={rightCase.pred_pos}
                appearance={appearance}
                attention={rightRes}
                headRef={ref}
                headLabel={head}
                targetLabel="下一个"
                ariaLabel={`顺序题 ${head} 注意力光弧`}
              />
              <div className="clue-top-list">
                {rightTop.map((w) => (
                  <span key={w.pos} className="clue-top-item mono">
                    pos {w.pos + 1} {formatToken(rightCase.tokens_clean[w.pos], appearance)} ·{" "}
                    {formatPct(w.weight)}
                  </span>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

/** Round-2 contrast sample: one real probe where the two solutions behave oppositely. */
function ContrastModal({
  track,
  probeIdx,
  probes,
  rule,
  engine,
  appearance,
  onClose,
}: {
  track: "induction" | "control";
  probeIdx: number;
  probes: EvalProbesFile;
  rule: number[];
  engine: NeuroScalpelEngine;
  appearance: TokenAppearance;
  onClose: () => void;
}) {
  const V = engine.config.vocab_size;
  const computed = useMemo(() => {
    if (track === "induction") {
      const probe = probes.induction_probes.find((p) => p.probe_idx === probeIdx);
      if (!probe) return null;
      const pair = probe.j1_pair;
      return {
        tokens: pair.tokens_clean,
        predPos: pair.pred_pos,
        targetTok: pair.target_tok,
        note: `复制探针 #${probe.probe_idx + 1} · test_idx ${probe.test_idx}`,
      };
    }
    const probe = probes.control_probes.find((p) => p.probe_idx === probeIdx);
    if (!probe) return null;
    const toks = probe.tokens;
    const base = engine.forward(toks);
    const a = engine.forward(toks, { zeroHeads: comboHeadRefs(DUEL_A) });
    const b = engine.forward(toks, { zeroHeads: comboHeadRefs(DUEL_B) });
    let chosen = toks.length - 2;
    for (let i = 0; i < toks.length - 1; i++) {
      const tt = rule[toks[i]];
      const bTop = argmaxRow(base.probs, i, V);
      const aTop = argmaxRow(a.probs, i, V);
      const b2Top = argmaxRow(b.probs, i, V);
      if (bTop === tt && (aTop === tt) !== (b2Top === tt)) {
        chosen = i;
        break;
      }
    }
    return {
      tokens: toks,
      predPos: chosen,
      targetTok: rule[toks[chosen]],
      note: `顺序探针 #${probe.probe_idx + 1} · ${probe.control_id} · 第 ${chosen + 1} 位预测点`,
    };
  }, [track, probeIdx, probes, rule, engine, V]);

  const results = useMemo(() => {
    if (!computed) return null;
    const base = engine.forward(computed.tokens);
    const a = engine.forward(computed.tokens, { zeroHeads: comboHeadRefs(DUEL_A) });
    const b = engine.forward(computed.tokens, { zeroHeads: comboHeadRefs(DUEL_B) });
    return {
      base: summarize(base, computed.predPos, computed.targetTok, V),
      a: summarize(a, computed.predPos, computed.targetTok, V),
      b: summarize(b, computed.predPos, computed.targetTok, V),
    };
  }, [computed, engine, V]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  if (!computed || !results) return null;
  const card = (title: string, sum: ResultSummary, tone: string) => (
    <div className={`ch-contrast-card ${tone}`}>
      <div className="ch-contrast-card-title">{title}</div>
      <div className="ch-contrast-pred">
        <span className="ch-detail-label">AI 选</span>
        <TokenFace token={sum.top1Token} appearance={appearance} size="sm" />
        <b className="mono">{formatPct(sum.top1Prob)}</b>
      </div>
      <div className="ch-contrast-line">
        目标 {formatToken(computed.targetTok, appearance)} 概率{" "}
        <b className="mono">{formatPct(sum.targetProb)}</b> · 第{" "}
        <b className="mono">{sum.targetRank}</b> 名
      </div>
    </div>
  );
  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="modal-panel ch-contrast-panel" role="dialog" aria-modal="true" aria-labelledby="contrast-title">
        <div className="modal-head">
          <div>
            <div className="modal-kicker">OPPOSITE BEHAVIOR · 两方案表现相反的真实样本</div>
            <h2 id="contrast-title">同一道题，两套双头方案给出相反表现</h2>
          </div>
          <button type="button" className="modal-close" onClick={onClose} aria-label="关闭样本复盘">
            ×
          </button>
        </div>
        <div className="modal-body">
          <div className="ch-detail-meta mono">
            {computed.note} · 目标 {formatToken(computed.targetTok, appearance)} · 浏览器实时重算
          </div>
          <div className="panel ch-detail-strip">
            <ProbeStrip
              tokens={computed.tokens}
              predPos={computed.predPos}
              appearance={appearance}
              targetLabel="被预测位"
              arcPlaceholder="点击「反例详情」可查看任意头的光弧"
              ariaLabel="对比样本输入序列"
            />
          </div>
          <div className="ch-contrast-grid">
            {card("基线（完整模型）", results.base, "base")}
            {card("关 L1H0 + L1H3（方案 A）", results.a, results.a.top1Token === computed.targetTok ? "warn" : "ok")}
            {card("关 L1H1 + L1H3（方案 B）", results.b, results.b.top1Token === computed.targetTok ? "warn" : "ok")}
          </div>
          <p className="ch-detail-note">
            两套方案在「同一批 100 条样本」里各有胜负；点开任意一条真实样本都能看到浏览器实时重算的预测与概率。
            单题更稳 ≠ 整批更稳。
          </p>
        </div>
      </div>
    </div>
  );
}

function DuelLamps({
  cells,
  kind,
  running,
}: {
  cells: Array<InductionCell | ControlCell | null>;
  kind: "induction" | "control";
  running: boolean;
}) {
  return (
    <div className="duel-lamps" aria-label={kind === "induction" ? "复制题 50 格灯" : "顺序题 50 格灯"}>
      {cells.map((cell, i) => {
        let cls = "pending";
        let label = `#${i + 1} 待检测`;
        if (cell) {
          if (kind === "induction") {
            const c = cell as InductionCell;
            if (!c.baseOk) {
              cls = "na";
              label = `复制探针 #${i + 1}：基线未答对（不计分母）`;
            } else if (c.flipped) {
              cls = "flipped";
              label = `复制探针 #${i + 1}：已翻错`;
            } else {
              cls = "noeffect";
              label = `复制探针 #${i + 1}：未起效`;
            }
          } else {
            const c = cell as ControlCell;
            if (!c.baseAllOk) {
              cls = "na";
              label = `顺序探针 #${i + 1}：基线未答对（不计分母）`;
            } else if (c.kept) {
              cls = "kept";
              label = `顺序探针 #${i + 1}：保住`;
            } else {
              cls = "harmed";
              label = `顺序探针 #${i + 1}：误伤`;
            }
          }
        } else if (running) {
          cls = "pending loading";
        }
        return <span key={i} className={`scan-lamp ${cls}`} title={label} aria-label={label} />;
      })}
    </div>
  );
}

export function Challenge({
  engine,
  casesFile,
  probes,
  meta,
  appearance,
  runForward,
  onSendToResearch,
}: ChallengeProps) {
  const V = engine.config.vocab_size;
  const rule = useMemo(() => getMarkovRule(meta), [meta]);
  const logEvent = useReportLog();

  const leftCase = useMemo(() => {
    const c = casesFile.cases.find((x) => x.case_id === MAIN_CASE_ID);
    if (!c) throw new Error(`cases.json 缺少 ${MAIN_CASE_ID}`);
    return c;
  }, [casesFile]);
  const rightCase = useMemo(() => {
    const c = casesFile.cases.find((x) => x.case_id === CONTROL_CASE_ID);
    if (!c) throw new Error(`cases.json 缺少 ${CONTROL_CASE_ID}`);
    return c;
  }, [casesFile]);

  const [baseline] = useState(() => ({
    left: runForward(leftCase.tokens_clean),
    right: runForward(rightCase.tokens_clean),
  }));
  const leftBaseSum = useMemo(
    () => summarize(baseline.left, leftCase.pred_pos, leftCase.target_tok, V),
    [baseline, leftCase, V],
  );
  const rightBaseSum = useMemo(
    () => summarize(baseline.right, rightCase.pred_pos, rightCase.target_tok, V),
    [baseline, rightCase, V],
  );
  const repeat = useMemo(
    () => findRepeatPattern(leftCase.tokens_clean, leftCase.pred_pos),
    [leftCase],
  );
  const rightPrefix = useMemo(
    () => rightCase.tokens_clean.slice(0, rightCase.pred_pos + 1),
    [rightCase],
  );
  const rightRuleChain = useMemo(() => {
    const chain = rightPrefix.slice(-5);
    return [...chain, rule[chain[chain.length - 1]]];
  }, [rightPrefix, rule]);

  // ---------------- Round 1 state ----------------
  const [selected, setSelected] = useState<string[]>([]);
  const [lastTouched, setLastTouched] = useState<string | null>(null);
  const [hoverHead, setHoverHead] = useState<string | null>(null);
  const [hint, setHint] = useState<string | null>(null);
  const [leftRes, setLeftRes] = useState<ForwardResult>(baseline.left);
  const [rightRes, setRightRes] = useState<ForwardResult>(baseline.right);
  const [displayHeads, setDisplayHeads] = useState<string[] | null>(null);
  const [attempts, setAttempts] = useState<Attempt[]>([]);
  const [passedHeads, setPassedHeads] = useState<string[] | null>(null);
  const [usedReference, setUsedReference] = useState(false);
  const [highlightedAttempt, setHighlightedAttempt] = useState<number | null>(null);
  const [hintsShown, setHintsShown] = useState(1);
  const [showSpectra, setShowSpectra] = useState<{ copy: boolean; order: boolean }>({
    copy: false,
    order: false,
  });
  const [clueOpen, setClueOpen] = useState(false);
  const [clueHead, setClueHead] = useState<string>("L1H3");
  const [round, setRound] = useState<RoundId>(1);
  const goRound = (next: RoundId) => {
    if (next !== 1 && !passedHeads) return;
    setRound(next);
    logEvent({ specimen: "memory", view: "挑战", action: `切换轮次 → 第 ${next} 轮`, status: "轮次导航" });
  };

  const [reveal, setReveal] = useState<RevealState>({
    status: "idle",
    progress: 0,
    total: 36,
    combos: [],
  });
  const [scan, setScan] = useState<ScanState>({
    status: "idle",
    combo: [],
    indCells: [],
    ctrlCells: [],
    summary: null,
    error: null,
  });
  const [detail, setDetail] = useState<DetailState | null>(null);

  const clientRef = useRef<ScanClient | null>(null);
  const scanRunRef = useRef<string | null>(null);
  const mountedRef = useRef(true);
  const getClient = useCallback((): ScanClient => {
    if (!clientRef.current) clientRef.current = new ScanClient("memory");
    return clientRef.current;
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      scanRunRef.current = null;
      clientRef.current?.dispose();
      clientRef.current = null;
    };
  }, []);

  const evaluateCombo = useCallback(
    (heads: string[]): ComboEval => {
      const zeroHeads = comboHeadRefs(heads);
      const lS = summarize(
        engine.forward(leftCase.tokens_clean, { zeroHeads }),
        leftCase.pred_pos,
        leftCase.target_tok,
        V,
      );
      const rS = summarize(
        engine.forward(rightCase.tokens_clean, { zeroHeads }),
        rightCase.pred_pos,
        rightCase.target_tok,
        V,
      );
      const leftOk = lS.top1Token === leftCase.target_tok;
      const rightOk = rS.top1Token === rightCase.target_tok;
      return {
        heads,
        label: heads.join(" + "),
        leftOk,
        rightOk,
        pass: !leftOk && rightOk,
        leftTop1: lS.top1Token,
        leftTargetProb: lS.targetProb,
        leftRank: lS.targetRank,
        rightTop1: rS.top1Token,
        rightTargetProb: rS.targetProb,
        rightRank: rS.targetRank,
      };
    },
    [engine, leftCase, rightCase, V],
  );

  // Post-pass full scan: 8 singles + 28 pairs on the current 2 questions.
  useEffect(() => {
    if (!passedHeads) return;
    let cancelled = false;
    const combos = allSingleAndPairCombos();
    setReveal({ status: "running", progress: 0, total: combos.length, combos: [] });
    const results: ComboEval[] = [];
    let idx = 0;
    let timer = 0;
    const tick = () => {
      if (cancelled) return;
      const frameStart = performance.now();
      while (idx < combos.length && performance.now() - frameStart < 20) {
        results.push(evaluateCombo(combos[idx++]));
      }
      if (idx < combos.length) {
        setReveal({ status: "running", progress: idx, total: combos.length, combos: [...results] });
        timer = window.setTimeout(tick, 0);
      } else {
        setReveal({ status: "done", progress: combos.length, total: combos.length, combos: [...results] });
      }
    };
    timer = window.setTimeout(tick, 40);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [passedHeads, evaluateCombo]);

  const attemptsLeft = Math.max(0, MAX_ATTEMPTS - attempts.length);
  const selectedKey = selected.length ? comboKey(selected) : "";
  const duplicateIndex = selectedKey
    ? attempts.findIndex((a) => comboKey(a.heads) === selectedKey)
    : -1;
  const canExperiment =
    !passedHeads && selected.length >= 1 && selected.length <= MAX_SWITCHES && attemptsLeft > 0;
  const clueHeadActive =
    hoverHead ?? (lastTouched && selected.includes(lastTouched) ? lastTouched : selected[0] ?? null);
  const clueRef = clueHeadActive ? parseHeadId(clueHeadActive) : null;

  const leftCurSum = useMemo(
    () => summarize(leftRes, leftCase.pred_pos, leftCase.target_tok, V),
    [leftRes, leftCase, V],
  );
  const rightCurSum = useMemo(
    () => summarize(rightRes, rightCase.pred_pos, rightCase.target_tok, V),
    [rightRes, rightCase, V],
  );
  const leftCurOk = leftCurSum.top1Token === leftCase.target_tok;
  const rightCurOk = rightCurSum.top1Token === rightCase.target_tok;
  const lastAttempt = attempts.length > 0 ? attempts[attempts.length - 1] : null;
  const rightAlarm = Boolean(lastAttempt && !lastAttempt.rightOk && !passedHeads);

  const winningAttempt = useMemo<Attempt | null>(() => {
    const found = attempts.find((a) => a.passed) ?? null;
    if (found) return found;
    if (!usedReference || !passedHeads) return null;
    return {
      index: attempts.length + 1,
      heads: passedHeads,
      leftSum: leftCurSum,
      rightSum: rightCurSum,
      leftOk: false,
      rightOk: true,
      passed: true,
      reference: true,
    };
  }, [attempts, usedReference, passedHeads, leftCurSum, rightCurSum]);

  const passCombos = useMemo(() => reveal.combos.filter((c) => c.pass), [reveal.combos]);
  const minSwitches = useMemo(
    () => (passCombos.length ? Math.min(...passCombos.map((c) => c.heads.length)) : 0),
    [passCombos],
  );
  const minPassCombos = useMemo(
    () => passCombos.filter((c) => c.heads.length === minSwitches),
    [passCombos, minSwitches],
  );
  const singlesAllFail =
    reveal.status === "done" &&
    reveal.combos.filter((c) => c.heads.length === 1).every((c) => !c.pass);

  // Live single-question readings for the two known effective dual solutions.
  const solutionEvals = useMemo(() => {
    const defs = [
      { key: "A", heads: DUEL_A, name: "L1H0 + L1H3" },
      { key: "B", heads: DUEL_B, name: "L1H1 + L1H3" },
    ];
    return defs.map((d) => ({ ...d, eval: evaluateCombo(d.heads) }));
  }, [evaluateCombo]);

  // ---------------- Duel scan (round 2) ----------------
  const emptyDuel = (combo: string[]): DuelScanState => ({
    status: "idle",
    combo,
    indCells: [],
    ctrlCells: [],
    summary: null,
    error: null,
  });
  const [bet, setBet] = useState<"A" | "B" | null>(null);
  const [duelA, setDuelA] = useState<DuelScanState>(emptyDuel(DUEL_A));
  const [duelB, setDuelB] = useState<DuelScanState>(emptyDuel(DUEL_B));
  const duelClientsRef = useRef<Partial<Record<DuelSlot, ScanClient>>>({});
  const duelRunRef = useRef<Partial<Record<DuelSlot, string>>>({});
  const [duelReveal, setDuelReveal] = useState<{
    lit: number;
    playing: boolean;
    replaying: boolean;
    skipped: boolean;
  }>({ lit: 0, playing: false, replaying: false, skipped: false });
  const duelARef = useRef(duelA);
  duelARef.current = duelA;
  const duelBRef = useRef(duelB);
  duelBRef.current = duelB;
  const [contrast, setContrast] = useState<{ track: "induction" | "control"; probeIdx: number } | null>(
    null,
  );

  useEffect(() => {
    return () => {
      duelClientsRef.current.A?.dispose();
      duelClientsRef.current.B?.dispose();
      duelClientsRef.current = {};
    };
  }, []);

  const getDuelClient = (slot: DuelSlot): ScanClient => {
    if (!duelClientsRef.current[slot]) {
      duelClientsRef.current[slot] = new ScanClient("memory");
    }
    return duelClientsRef.current[slot]!;
  };

  const handleDuelError = (slot: DuelSlot, runId: string, message: string) => {
    if (!mountedRef.current || duelRunRef.current[slot] !== runId) return;
    // Stop both slots immediately: terminate workers, freeze lighting animation,
    // keep the user's bet, and surface one retry action for a fresh Worker.
    duelRunRef.current = {};
    duelClientsRef.current.A?.cancel();
    duelClientsRef.current.B?.cancel();
    setDuelReveal((prev) => ({ ...prev, playing: false, replaying: false }));
    const toError = (prev: DuelScanState): DuelScanState =>
      prev.status === "done" ? prev : { ...prev, status: "error", error: message };
    setDuelA(toError);
    setDuelB(toError);
    logEvent({
      specimen: "memory",
      view: "挑战 · 第二轮",
      action: "Worker 加载失败，保留原押注等待联网重试",
      sample: `方案 ${slot}`,
      params: { slot, message },
      status: "失败",
    });
  };

  const startDuelSlot = (slot: DuelSlot, combo: string[]): string => {
    const client = getDuelClient(slot);
    const runId = nextScanRunId("memory", `duel-${slot}`);
    duelRunRef.current[slot] = runId;
    const setter = slot === "A" ? setDuelA : setDuelB;
    setter({
      status: "running",
      combo,
      indCells: emptyCells<InductionCell>(N_PROBES),
      ctrlCells: emptyCells<ControlCell>(N_PROBES),
      summary: null,
      error: null,
    });
    client.runScan100(
      { zeroHeads: comboHeadRefs(combo), runId, specimenId: "memory" },
      {
        onCell: (cell) => {
          if (!mountedRef.current || duelRunRef.current[slot] !== runId) return;
          setter((prev) => {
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
          if (!mountedRef.current || duelRunRef.current[slot] !== runId) return;
          setter((prev) => ({ ...prev, status: "done", summary }));
          logEvent({
            specimen: "memory",
            view: "挑战 · 第二轮",
            action: `同一批 100 条样本复验完成（方案 ${slot}）`,
            sample: `pairs_test_j1 50 抽样 + control 50 抽样（seed=${probes.seed}）`,
            params: { combo, runId, specimenId: "memory" },
            result: {
              indFlipped: summary.indFlipped,
              indBaseCorrect: summary.indBaseCorrect,
              indNoEffect: summary.indNoEffect,
              indBaseWrong: summary.indBaseWrong,
              ctrlKept: summary.ctrlKept,
              ctrlBaseCorrect: summary.ctrlBaseCorrect,
              ctrlHarmed: summary.ctrlHarmed,
              elapsedMs: Number(summary.elapsedMs.toFixed(1)),
              forwardCount: summary.forwardCount,
            },
            denominators: {
              inductionBaseCorrect: summary.indBaseCorrect,
              controlBaseCorrect: summary.ctrlBaseCorrect,
              inductionTotal: summary.indTotal,
              controlTotal: summary.ctrlTotal,
            },
            baseline: {
              indBaseWrong: summary.indBaseWrong,
              ctrlMeanAbsChangePp: Number(summary.ctrlMeanAbsChangePp.toFixed(3)),
            },
            status: "完成",
          });
        },
        onError: (message) => {
          handleDuelError(slot, runId, message);
        },
      },
    );
    return runId;
  };

  const retryDuel = () => {
    if (!bet) return;
    duelRunRef.current = {};
    duelClientsRef.current.A?.cancel();
    duelClientsRef.current.B?.cancel();
    setContrast(null);
    const reduced = prefersReducedMotion();
    setDuelReveal({
      lit: reduced ? DUEL_TOTAL : 0,
      playing: !reduced,
      replaying: false,
      skipped: reduced,
    });
    logEvent({
      specimen: "memory",
      view: "挑战 · 第二轮",
      action: "Worker 加载失败后点击联网重试（保留原押注）",
      params: { bet: bet === "A" ? "L1H0+L1H3" : "L1H1+L1H3", reducedMotion: reduced },
      status: "重试",
    });
    const runA = startDuelSlot("A", DUEL_A);
    // A synchronous constructor failure aborts both slots; don't restart B.
    if (duelRunRef.current.A !== runA) return;
    startDuelSlot("B", DUEL_B);
  };

  const placeBet = (choice: "A" | "B") => {
    if (bet) return;
    setBet(choice);
    const reduced = prefersReducedMotion();
    setDuelReveal({
      lit: reduced ? DUEL_TOTAL : 0,
      playing: !reduced,
      replaying: false,
      skipped: reduced,
    });
    logEvent({
      specimen: "memory",
      view: "挑战 · 第二轮",
      action: "双解押注",
      params: { bet: choice === "A" ? "L1H0+L1H3" : "L1H1+L1H3", reducedMotion: reduced },
      status: "已押注",
    });
    const runA = startDuelSlot("A", DUEL_A);
    if (duelRunRef.current.A !== runA) return;
    startDuelSlot("B", DUEL_B);
  };

  // Synchronised paced lamp reveal (both slots advance on the same step; data stays intact).
  useEffect(() => {
    if (!bet || !duelReveal.playing) return;
    const timer = window.setInterval(() => {
      setDuelReveal((prev) => {
        if (!prev.playing || prev.lit >= DUEL_TOTAL) return prev;
        const step = prev.lit;
        const a = duelARef.current;
        const b = duelBRef.current;
        const ready =
          step < N_PROBES
            ? Boolean(a.indCells[step] && b.indCells[step])
            : Boolean(a.ctrlCells[step - N_PROBES] && b.ctrlCells[step - N_PROBES]);
        if (!ready) return prev;
        const next = step + 1;
        if (next >= DUEL_TOTAL) return { ...prev, lit: DUEL_TOTAL, playing: false };
        return { ...prev, lit: next };
      });
    }, DUEL_LIGHT_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [bet, duelReveal.playing]);

  const skipDuelLighting = () => {
    if (!bet) return;
    const litBefore = duelReveal.lit;
    setDuelReveal((prev) => ({
      ...prev,
      lit: DUEL_TOTAL,
      playing: false,
      skipped: true,
    }));
    logEvent({
      specimen: "memory",
      view: "挑战 · 第二轮",
      action: "跳过亮灯动画，直看最终真实结算",
      sample: `方案 ${bet} · 已亮 ${litBefore}/100`,
      params: { bet, litBefore, litAfter: DUEL_TOTAL },
      status: "跳过亮灯",
    });
  };

  const replayDuelLighting = () => {
    if (!bet || !duelABDone) return;
    setDuelReveal({ lit: 0, playing: true, replaying: true, skipped: false });
    logEvent({
      specimen: "memory",
      view: "挑战 · 第二轮",
      action: "复看亮灯过程（重放已算出的 100 格，不重算）",
      sample: `方案 ${bet}`,
      params: {
        bet,
        forwardCount:
          (duelA.summary?.forwardCount ?? 0) + (duelB.summary?.forwardCount ?? 0),
        recompute: false,
      },
      status: "复看亮灯",
    });
  };

  const duelABDone = duelA.status === "done" && duelB.status === "done";
  const duelFailed = duelA.status === "error" || duelB.status === "error";
  const duelError = duelA.error ?? duelB.error ?? null;
  const duelCompare = useMemo(() => {
    if (!duelABDone || duelReveal.lit < DUEL_TOTAL || !duelA.summary || !duelB.summary) {
      return null;
    }
    const sa = duelA.summary;
    const sb = duelB.summary;
    const aIndRate = sa.indBaseCorrect ? sa.indFlipped / sa.indBaseCorrect : 0;
    const bIndRate = sb.indBaseCorrect ? sb.indFlipped / sb.indBaseCorrect : 0;
    const aCtrlRate = sa.ctrlBaseCorrect ? sa.ctrlKept / sa.ctrlBaseCorrect : 0;
    const bCtrlRate = sb.ctrlBaseCorrect ? sb.ctrlKept / sb.ctrlBaseCorrect : 0;
    const aWinsInd = sa.indFlipped > sb.indFlipped;
    const bWinsInd = sb.indFlipped > sa.indFlipped;
    const aWinsCtrl = sa.ctrlKept > sb.ctrlKept;
    const bWinsCtrl = sb.ctrlKept > sa.ctrlKept;
    let winner: "A" | "B" | "tie" = "tie";
    if ((aWinsInd && !bWinsCtrl) || (aWinsCtrl && !bWinsInd)) winner = "A";
    else if ((bWinsInd && !aWinsCtrl) || (bWinsCtrl && !aWinsInd)) winner = "B";
    else if (aIndRate + aCtrlRate > bIndRate + bCtrlRate) winner = "A";
    else if (bIndRate + bCtrlRate > aIndRate + aCtrlRate) winner = "B";
    return { winner, aIndRate, bIndRate, aCtrlRate, bCtrlRate };
  }, [duelABDone, duelReveal.lit, duelA.summary, duelB.summary]);

  const contrastCandidate = useMemo(() => {
    if (!duelABDone) return null;
    for (let i = 0; i < N_PROBES; i++) {
      const a = duelA.indCells[i];
      const b = duelB.indCells[i];
      if (a && b && a.baseOk && b.baseOk && a.flipped !== b.flipped) {
        return { track: "induction" as const, probeIdx: a.probeIdx };
      }
    }
    for (let i = 0; i < N_PROBES; i++) {
      const a = duelA.ctrlCells[i];
      const b = duelB.ctrlCells[i];
      if (a && b && a.baseAllOk && b.baseAllOk && a.kept !== b.kept) {
        return { track: "control" as const, probeIdx: a.probeIdx };
      }
    }
    return null;
  }, [duelABDone, duelA, duelB]);

  // ---------------- Round 3 state ----------------
  const r3Probe = useMemo(
    () =>
      probes.control_probes.find((p) => p.control_id === R3_CONTROL_ID) ??
      probes.control_probes[0],
    [probes],
  );
  const r3Tokens = r3Probe.tokens;
  const [r3Read, setR3Read] = useState(1);
  const [r3Mode, setR3Mode] = useState<"base" | "dual">("base");
  const r3BaseRes = useMemo(() => engine.forward(r3Tokens), [engine, r3Tokens]);
  const r3DualRes = useMemo(
    () => engine.forward(r3Tokens, { zeroHeads: comboHeadRefs(DUEL_A) }),
    [engine, r3Tokens],
  );
  const r3PredPos = r3Read - 1;
  const r3BaseTop = {
    token: argmaxRow(r3BaseRes.probs, r3PredPos, V),
    prob: r3BaseRes.probs[r3PredPos * V + argmaxRow(r3BaseRes.probs, r3PredPos, V)],
  };
  const r3DualTop = {
    token: argmaxRow(r3DualRes.probs, r3PredPos, V),
    prob: r3DualRes.probs[r3PredPos * V + argmaxRow(r3DualRes.probs, r3PredPos, V)],
  };
  const r3Truth = rule[r3Tokens[r3PredPos]];
  const r3Caught = r3PredPos === R3_STEP_READ - 1;
  const r3BaseTruthProb = r3BaseRes.probs[r3PredPos * V + r3Truth];
  const r3DualTruthProb = r3DualRes.probs[r3PredPos * V + r3Truth];
  const [r3ControlStats, setR3ControlStats] = useState<{ total: number; harmed: number } | null>(
    null,
  );

  // Live denominator check for the counterexample card: how many of the 50 sampled
  // fixed-order control probes are harmed by zeroing L1H0 + L1H3.
  useEffect(() => {
    if (round !== 3 || !r3Caught || r3ControlStats) return;
    let cancelled = false;
    const timer = window.setTimeout(() => {
      if (cancelled) return;
      const zeroHeads = comboHeadRefs(DUEL_A);
      let baseOkTotal = 0;
      let harmed = 0;
      for (const p of probes.control_probes) {
        const L = p.tokens.length;
        const base = engine.forward(p.tokens);
        const after = engine.forward(p.tokens, { zeroHeads });
        let baseOk = true;
        let afterOk = true;
        for (let i = 0; i < L - 1; i++) {
          const tt = rule[p.tokens[i]];
          if (argmaxRow(base.probs, i, V) !== tt) baseOk = false;
          if (argmaxRow(after.probs, i, V) !== tt) afterOk = false;
        }
        if (baseOk) baseOkTotal += 1;
        if (baseOk && !afterOk) harmed += 1;
      }
      if (cancelled) return;
      setR3ControlStats({ total: baseOkTotal, harmed });
      logEvent({
        specimen: "memory",
        view: "挑战 · 第三轮",
        action: "实时核对反例所属分母（固定顺序对照抽样）",
        sample: `#${r3Probe.probe_idx + 1} ${r3Probe.control_id}`,
        params: { controlSample: probes.control_probes.length, zeroHeads: DUEL_A },
        result: { baseOkTotal, harmed, kept: baseOkTotal - harmed },
        status: "分母核对完成",
      });
    }, 80);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    round,
    r3Caught,
    r3ControlStats,
    probes.control_probes,
    engine,
    rule,
    V,
    r3Probe.probe_idx,
    r3Probe.control_id,
    logEvent,
  ]);

  const onChangeR3Read = (val: number) => {
    setR3Read(val);
    if (val - 1 === R3_STEP_READ - 1) {
      logEvent({
        specimen: "memory",
        view: "挑战 · 第三轮",
        action: "抓到第 21 步反例",
        sample: `#${r3Probe.probe_idx + 1} ${r3Probe.control_id}`,
        params: { readCount: val, predPos: val - 1, tokens: r3Tokens },
        result: {
          baseTop1: r3BaseRes.probs[(val - 1) * V + argmaxRow(r3BaseRes.probs, val - 1, V)],
          baseTop1Token: argmaxRow(r3BaseRes.probs, val - 1, V),
          dualTop1Token: argmaxRow(r3DualRes.probs, val - 1, V),
          dualTop1Prob: r3DualRes.probs[(val - 1) * V + argmaxRow(r3DualRes.probs, val - 1, V)],
          baseTruthProb: r3BaseRes.probs[(val - 1) * V + rule[r3Tokens[val - 1]]],
          dualTruthProb: r3DualRes.probs[(val - 1) * V + rule[r3Tokens[val - 1]]],
        },
        status: "反例命中",
      });
    }
  };

  const sendR3ToResearch = () => {
    const label = `#${r3Probe.probe_idx + 1} ${r3Probe.control_id} · 读至第 ${r3Read} 个`;
    logEvent({
      specimen: "memory",
      view: "挑战 · 第三轮",
      action: "带这条输入去自由研究",
      sample: `#${r3Probe.probe_idx + 1} ${r3Probe.control_id}`,
      params: { readCount: r3Read, predPos: r3PredPos, tokens: r3Tokens },
      status: "跳转自由研究",
    });
    onSendToResearch([...r3Tokens], r3PredPos, label);
  };

  // ---------------- Round 1 handlers ----------------
  const toggleHead = (id: string) => {
    if (passedHeads) return;
    setLastTouched(id);
    setClueHead(id);
    setHighlightedAttempt(null);
    setSelected((prev) => {
      if (prev.includes(id)) {
        setHint(null);
        return prev.filter((x) => x !== id);
      }
      if (prev.length >= MAX_SWITCHES) {
        setHint("每次最多关 2 个开关：先取消一个已选开关，再选新的。");
        return prev;
      }
      setHint(null);
      return sortHeads([...prev, id]);
    });
  };

  const runExperiment = () => {
    if (!canExperiment) return;
    const heads = sortHeads(selected);
    const dup = attempts.findIndex((a) => comboKey(a.heads) === comboKey(heads));
    if (dup >= 0) {
      setHighlightedAttempt(dup);
      setHint(
        `这组开关（${heads.join(" + ")}）已经试过，不扣实验次数；已高亮下方第 ${dup + 1} 张历史卡。`,
      );
      setDisplayHeads(attempts[dup].heads);
      // Recompute live so the top readout matches the highlighted record.
      const zeroHeads = comboHeadRefs(attempts[dup].heads);
      setLeftRes(runForward(leftCase.tokens_clean, { zeroHeads }));
      setRightRes(runForward(rightCase.tokens_clean, { zeroHeads }));
      logEvent({
        specimen: "memory",
        view: "挑战 · 第一轮",
        action: "重复提交已试组合（不扣次数）",
        sample: `${leftCase.case_id} / ${rightCase.case_id}`,
        params: { heads: attempts[dup].heads, attemptIndex: dup + 1 },
        status: "指回历史卡",
      });
      window.setTimeout(() => {
        document.getElementById(`ch-att-${dup}`)?.scrollIntoView({
          behavior: prefersReducedMotion() ? "auto" : "smooth",
          block: "center",
        });
      }, 30);
      return;
    }
    const zeroHeads = comboHeadRefs(heads);
    const lRes = runForward(leftCase.tokens_clean, { zeroHeads });
    const rRes = runForward(rightCase.tokens_clean, { zeroHeads });
    const leftSum = summarize(lRes, leftCase.pred_pos, leftCase.target_tok, V);
    const rightSum = summarize(rRes, rightCase.pred_pos, rightCase.target_tok, V);
    const leftOk = leftSum.top1Token === leftCase.target_tok;
    const rightOk = rightSum.top1Token === rightCase.target_tok;
    const pass = !leftOk && rightOk;
    const att: Attempt = {
      index: attempts.length + 1,
      heads,
      leftSum,
      rightSum,
      leftOk,
      rightOk,
      passed: pass,
    };
    setLeftRes(lRes);
    setRightRes(rRes);
    setDisplayHeads(heads);
    setAttempts((prev) => [...prev, att]);
    setHint(null);
    setHighlightedAttempt(null);
    logEvent({
      specimen: "memory",
      view: "挑战 · 第一轮",
      action: `第 ${att.index} 次盲测实验（关 ${heads.join(" + ")}）`,
      sample: `${leftCase.case_id} / ${rightCase.case_id}`,
      params: { heads, attempt: att.index, left_pred_pos: leftCase.pred_pos, right_pred_pos: rightCase.pred_pos },
      result: {
        leftOk,
        rightOk,
        leftTop1: leftSum.top1Token,
        leftTargetProb: Number(leftSum.targetProb.toFixed(6)),
        leftRank: leftSum.targetRank,
        rightTop1: rightSum.top1Token,
        rightTargetProb: Number(rightSum.targetProb.toFixed(6)),
        rightRank: rightSum.targetRank,
        pass,
      },
      baseline: {
        leftTargetProb: Number(leftBaseSum.targetProb.toFixed(6)),
        rightTargetProb: Number(rightBaseSum.targetProb.toFixed(6)),
      },
      status: pass ? "通过" : rightOk ? "复制题仍答对" : "顺序题受损",
    });
    if (pass) {
      setPassedHeads(heads);
      setSelected(heads);
      setLastTouched(heads[heads.length - 1] ?? null);
    }
  };

  const useReferenceSolution = () => {
    const heads = ["L1H0", "L1H3"];
    const zeroHeads = comboHeadRefs(heads);
    const lRes = runForward(leftCase.tokens_clean, { zeroHeads });
    const rRes = runForward(rightCase.tokens_clean, { zeroHeads });
    setLeftRes(lRes);
    setRightRes(rRes);
    setSelected(heads);
    setDisplayHeads(heads);
    setPassedHeads(heads);
    setUsedReference(true);
    setHint(null);
    logEvent({
      specimen: "memory",
      view: "挑战 · 第一轮",
      action: "查看参考解并继续",
      params: { heads },
      status: "参考解模式",
    });
  };

  const resetChallenge = () => {
    scanRunRef.current = null;
    clientRef.current?.cancel();
    setSelected([]);
    setLastTouched(null);
    setHoverHead(null);
    setHint(null);
    setLeftRes(baseline.left);
    setRightRes(baseline.right);
    setDisplayHeads(null);
    setAttempts([]);
    setPassedHeads(null);
    setUsedReference(false);
    setHighlightedAttempt(null);
    setHintsShown(1);
    setReveal({ status: "idle", progress: 0, total: 36, combos: [] });
    setScan({
      status: "idle",
      combo: [],
      indCells: [],
      ctrlCells: [],
      summary: null,
      error: null,
    });
    setDetail(null);
    setBet(null);
    setDuelA(emptyDuel(DUEL_A));
    setDuelB(emptyDuel(DUEL_B));
    setDuelReveal({ lit: 0, playing: false, replaying: false, skipped: false });
    duelRunRef.current = {};
    duelClientsRef.current.A?.cancel();
    duelClientsRef.current.B?.cancel();
    setContrast(null);
    setR3Read(1);
    setR3Mode("base");
    setR3ControlStats(null);
    setShowSpectra({ copy: false, order: false });
    setRound(1);
    logEvent({ specimen: "memory", view: "挑战", action: "重开挑战", status: "重置" });
  };

  const startScan = () => {
    if (!passedHeads) return;
    scanRunRef.current = null;
    clientRef.current?.cancel();
    const combo = sortHeads(passedHeads);
    const client = getClient();
    const runId = nextScanRunId("memory", "r1");
    scanRunRef.current = runId;
    setScan({
      status: "running",
      combo,
      indCells: emptyCells<InductionCell>(N_PROBES),
      ctrlCells: emptyCells<ControlCell>(N_PROBES),
      summary: null,
      error: null,
    });
    client.runScan100(
      { zeroHeads: comboHeadRefs(combo), runId, specimenId: "memory" },
      {
        onCell: (cell) => {
          if (!mountedRef.current || scanRunRef.current !== runId) return;
          setScan((prev) => {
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
          if (!mountedRef.current || scanRunRef.current !== runId) return;
          scanRunRef.current = null;
          setScan((prev) => ({ ...prev, status: "done", summary }));
          logEvent({
            specimen: "memory",
            view: "挑战 · 第一轮",
            action: "同一批 100 条样本复验完成",
            sample: `pairs_test_j1 50 抽样 + control 50 抽样（seed=${probes.seed}）`,
            params: { combo, runId, specimenId: "memory" },
            result: {
              indFlipped: summary.indFlipped,
              indBaseCorrect: summary.indBaseCorrect,
              ctrlKept: summary.ctrlKept,
              ctrlBaseCorrect: summary.ctrlBaseCorrect,
              elapsedMs: Number(summary.elapsedMs.toFixed(1)),
              forwardCount: summary.forwardCount,
            },
            denominators: {
              inductionBaseCorrect: summary.indBaseCorrect,
              controlBaseCorrect: summary.ctrlBaseCorrect,
            },
            status: "完成",
          });
        },
        onError: (message) => {
          if (!mountedRef.current || scanRunRef.current !== runId) return;
          scanRunRef.current = null;
          setScan((prev) => ({ ...prev, status: "error", error: message }));
          logEvent({
            specimen: "memory",
            view: "挑战 · 第一轮",
            action: "复验 Worker 加载失败（保留通关方案，可联网重试）",
            params: { combo, runId, specimenId: "memory", message },
            status: "失败",
          });
        },
      },
    );
  };

  const openDetail = (cell: ProbeCell, combo: string[]) => {
    setDetail({
      track: cell.track,
      probeIdx: cell.probeIdx,
      combo: sortHeads(combo),
      cell,
    });
  };

  const scanLit =
    scan.indCells.filter(Boolean).length + scan.ctrlCells.filter(Boolean).length;

  const counterexample = useMemo(() => {
    if (scan.status !== "done") return null;
    const harmed = scan.ctrlCells.filter(
      (c): c is ControlCell => c !== null && c.baseAllOk && !c.kept,
    );
    if (harmed.length > 0) {
      const best = [...harmed].sort(
        (a, b) =>
          b.flippedPositions.length - a.flippedPositions.length || b.worstDropPp - a.worstDropPp,
      )[0];
      return { kind: "control_harm" as const, cell: best, key: `control:${best.index}` };
    }
    const noEffect = scan.indCells.filter(
      (c): c is InductionCell => c !== null && c.baseOk && c.afterOk,
    );
    if (noEffect.length > 0) {
      const best = [...noEffect].sort((a, b) => b.afterProb - a.afterProb)[0];
      return { kind: "induction_no_effect" as const, cell: best, key: `induction:${best.index}` };
    }
    return null;
  }, [scan]);

  if (!leftCase || !rightCase) {
    return <ChallengeError message="cases.json 缺少 dev_086_2 或 control_start19_len28" />;
  }

  const leftTarget = leftCase.target_tok;
  const rightTarget = rightCase.target_tok;
  const displayLabel = displayHeads
    ? `关 ${displayHeads.join(" + ")}`
    : "基线实时预测";
  const emptyInd = emptyCells<InductionCell>(N_PROBES);
  const emptyCtrl = emptyCells<ControlCell>(N_PROBES);

  const renderQuestionCard = (
    side: "copy" | "order",
    cardTitle: string,
    kicker: string,
    tokens: number[],
    predPos: number,
    targetTok: number,
    res: ForwardResult,
    sum: ResultSummary,
    baseSum: ResultSummary,
    baseOk: boolean,
    stripExtra: ReactNode,
  ) => {
    const isCopy = side === "copy";
    const isRightAlarm = !isCopy && rightAlarm;
    const spectraOpen = showSpectra[side];
    return (
      <article
        className={`ch-card ${isCopy ? "ch-left" : "ch-right"}${baseOk ? "" : " is-wrong"}${
          isRightAlarm ? " is-alarm" : ""
        }`}
      >
        <header className="ch-card-head">
          <div>
            <span className="ch-card-kicker mono">{kicker}</span>
            <h2 className="ch-card-title">{cardTitle}</h2>
          </div>
          <span
            className={`ch-badge${isRightAlarm ? " alarm" : baseOk ? " ok" : " bad"}`}
          >
            {isRightAlarm ? "警报" : baseOk ? "答对" : "已答错"}
          </span>
        </header>

        <div className="ch-readout ch-core" aria-label={`${cardTitle} 核心读数：当前赢家与原目标概率`}>
          <div className="ch-core-stat is-winner">
            <span className="ch-core-cap">当前赢家</span>
            <div className="ch-pred-main">
              <span className="ch-pred-token">
                <TokenFace token={sum.top1Token} appearance={appearance} size="sm" />
              </span>
              <span className={`ch-pred-prob mono${baseOk ? " ok" : " bad"}`}>
                {formatPct(sum.top1Prob)}
              </span>
              <span className="ch-pred-rank mono">第 1 名</span>
            </div>
            <span className="ch-core-sub">{displayLabel}</span>
          </div>
          <div className="ch-core-stat is-target">
            <span className="ch-core-cap">原目标概率</span>
            <div className="ch-target-line">
              <span className="ch-inline-token">
                <TokenFace token={targetTok} appearance={appearance} size="xs" />
              </span>
              <b className="mono ch-core-target-prob">{formatPct(sum.targetProb)}</b>
              <span className="ch-rank-note">第 {sum.targetRank} 名</span>
              {displayHeads && (
                <span
                  className={`ch-delta ${
                    sum.targetProb < baseSum.targetProb ? "down" : "up"
                  }`}
                >
                  {formatSignedPp((sum.targetProb - baseSum.targetProb) * 100)}
                </span>
              )}
            </div>
            <span className="ch-core-sub">基线 {formatPct(baseSum.targetProb)}</span>
          </div>
        </div>

        <details className="ch-extra-details">
          <summary>
            <span>展开序列与注意力光弧</span>
            <small className="mono">
              当前线索：{clueHeadActive ?? clueHead}
            </small>
          </summary>
          <div className="ch-extra-body">
            <ProbeStrip
              tokens={tokens}
              predPos={predPos}
              appearance={appearance}
              attention={res}
              headRef={clueRef}
              headLabel={clueHeadActive}
              firstPositions={isCopy ? repeat?.firstPositions : undefined}
              secondPositions={isCopy ? repeat?.secondPositions : undefined}
              targetLabel="下一个"
              compactTarget
              arcPlaceholder={
                clueHeadActive
                  ? null
                  : "选中或悬停任意开关 → 同步显示真实注意力光弧；也可点下方「查看光弧线索」"
              }
              ariaLabel={`${cardTitle} ${predPos + 1} 位前缀`}
            />
            {stripExtra}
          </div>
        </details>

        {isRightAlarm && lastAttempt && (
          <div className="ch-alarm" role="alert">
            <span className="ch-alarm-lamp" aria-hidden="true" />
            <span>
              {!lastAttempt.leftOk
                ? "你让两道题都受影响了，试着把其中一个开关恢复"
                : "你伤到了右边的顺序题，试着把其中一个开关恢复"}
            </span>
          </div>
        )}

        {!spectraOpen ? (
          <button
            type="button"
            className="ch-spectrum-toggle"
            aria-expanded={false}
            onClick={() => setShowSpectra((prev) => ({ ...prev, [side]: true }))}
          >
            展开 {cardTitle} Top-8 频谱 ▾
          </button>
        ) : (
          <>
            <TopKSpectrum
              result={res}
              predPos={predPos}
              targetTok={targetTok}
              appearance={appearance}
              vocabSize={V}
              title={`${cardTitle} Top-8 频谱`}
            />
            <button
              type="button"
              className="ch-spectrum-toggle"
              aria-expanded={true}
              onClick={() => setShowSpectra((prev) => ({ ...prev, [side]: false }))}
            >
              收起 {cardTitle} Top-8 频谱 ▴
            </button>
          </>
        )}
      </article>
    );
  };

  return (
    <main className={`ch-wrap ch-round-${round}`}>
      <header className="ch-hero">
        <div className="ch-hero-main">
          <div className="ch-kicker mono">SPECIMEN I · 记忆脑 · 三轮因果闭环</div>
          <h1 className="ch-title">我想拆开它：只让 AI 忘掉一道题</h1>
          <p className="ch-mission">
            给小模型做定向微创干预：只干扰“照抄前文”的复制题，同时保住“固定顺序”题；同一个 AI 同时在答这两道题，第一轮先盲测找出达标的开关组合，通关后进入双解押注与亲手找反例。
          </p>
        </div>
        <div className="ch-hero-stats">
          <span className={`ch-chip${passedHeads ? " ok" : ""}`}>
            实验机会{" "}
            <b className="mono">
              {attemptsLeft}/{MAX_ATTEMPTS}
            </b>
          </span>
          <span className="ch-chip">
            每次最多关 <b className="mono">2</b> 个开关
          </span>
          <button
            type="button"
            className="ch-reset"
            onClick={resetChallenge}
            title="主动重开本关：清空全部尝试、关卡状态与旧 Worker 批次"
          >
            ↺ 重开挑战
          </button>
        </div>
      </header>

      <nav className="ch-round-tabs" aria-label="挑战三轮导航">
        <button
          type="button"
          className={`ch-round-tab${round === 1 ? " on" : ""}${passedHeads ? " done" : ""}`}
          onClick={() => goRound(1)}
        >
          <span className="ch-round-num mono">01</span>
          <span className="ch-round-name">只让 AI 忘掉一道题</span>
          <span className="ch-round-state">{passedHeads ? "已通关" : "进行中"}</span>
        </button>
        <button
          type="button"
          className={`ch-round-tab${round === 2 ? " on" : ""}`}
          disabled={!passedHeads}
          onClick={() => goRound(2)}
        >
          <span className="ch-round-num mono">02</span>
          <span className="ch-round-name">双解押注对决</span>
          <span className="ch-round-state">{passedHeads ? "可进入" : "通关后解锁"}</span>
        </button>
        <button
          type="button"
          className={`ch-round-tab${round === 3 ? " on" : ""}`}
          disabled={!passedHeads}
          onClick={() => goRound(3)}
        >
          <span className="ch-round-num mono">03</span>
          <span className="ch-round-name">亲手找出反例</span>
          <span className="ch-round-state">{passedHeads ? "可进入" : "通关后解锁"}</span>
        </button>
      </nav>

      {round === 1 && (
        <>
          <section className="ch-round-statusbar" aria-label="本关剩余机会槽与两题达标状态">
            <div className="ch-slots" role="status">
              <span className="ch-status-cap">剩余机会槽</span>
              <span className="ch-slot-pips" aria-hidden="true">
                {[0, 1, 2].map((i) => (
                  <i
                    key={i}
                    className={`ch-slot-pip${i < attemptsLeft ? " is-left" : " is-used"}`}
                  />
                ))}
              </span>
              <b className="mono">
                {attemptsLeft} / {MAX_ATTEMPTS}
              </b>
            </div>
            <div className="ch-track-status">
              <span className={`ch-quest-pill ${!leftCurOk ? "ok" : "bad"}`}>
                复制题当前：{!leftCurOk ? "已答错（达标）" : "仍答对（未达标）"}
              </span>
              <span className={`ch-quest-pill ${rightCurOk ? "ok" : "bad"}`}>
                顺序题当前：{rightCurOk ? "已保住（达标）" : "已受损（未达标）"}
              </span>
            </div>
            <span className="ch-status-hint">
              达标 = 复制题答错且顺序题保住；重复提交不扣次数，只有「重开挑战」会清空全部尝试与旧 Worker 批次。
            </span>
          </section>

          {/* Sticky mobile mini readouts for both questions */}
          <div className="ch-sticky-readout" aria-label="两题迷你读数">
            <div className={`ch-mini-q${leftCurOk ? " ok" : " bad"}`}>
              <span className="ch-mini-label">复制题</span>
              <span className="ch-mini-token">
                <TokenFace token={leftCurSum.top1Token} appearance={appearance} size="xs" />
              </span>
              <b className="mono">{formatPct(leftCurSum.top1Prob)}</b>
              <span className="ch-mini-status">{leftCurOk ? "答对" : "答错"}</span>
            </div>
            <div className={`ch-mini-q${rightCurOk ? " ok" : " bad"}`}>
              <span className="ch-mini-label">顺序题</span>
              <span className="ch-mini-token">
                <TokenFace token={rightCurSum.top1Token} appearance={appearance} size="xs" />
              </span>
              <b className="mono">{formatPct(rightCurSum.top1Prob)}</b>
              <span className="ch-mini-status">{rightCurOk ? "答对" : "答错"}</span>
            </div>
          </div>

          <section className="ch-dual" aria-label="复制题与顺序题实时同屏">
            {renderQuestionCard(
              "copy",
              "复制题",
              "COPY TRACK · 重复前文的规律",
              leftCase.tokens_clean,
              leftCase.pred_pos,
              leftTarget,
              leftRes,
              leftCurSum,
              leftBaseSum,
              leftCurOk,
              <div className="ch-repeat-line">
                <span className="ch-mini-tag">复制规律</span>
                {repeat ? (
                  <span>
                    <b className="seg-first-text">
                      {repeat.first.map((t) => formatToken(t, appearance)).join(" ")}
                    </b>{" "}
                    在前文再次出现为{" "}
                    <b className="seg-second-text">
                      {repeat.second.map((t) => formatToken(t, appearance)).join(" ")}
                    </b>
                    ，下一个应接重复片段的下一位。
                  </span>
                ) : (
                  <span>前文存在重复片段，需要从上下文中找出下一个图案。</span>
                )}
              </div>,
            )}
            {renderQuestionCard(
              "order",
              "顺序题",
              "FIXED-ORDER TRACK · 固定顺序规则",
              rightCase.tokens_clean,
              rightCase.pred_pos,
              rightTarget,
              rightRes,
              rightCurSum,
              rightBaseSum,
              rightCurOk,
              <div className="ch-rule-hint">
                <div className="ch-rule-line">
                  <span className="ch-mini-tag amber">固定顺序规则</span>
                  <span>每个图案只按同一条 32 环顺序决定下一个图案，不靠复制前文。真实前缀末段：</span>
                </div>
                <div className="ch-rule-chain" aria-label="固定顺序规则链">
                  {rightRuleChain.map((tok, i) => (
                    <span key={i} className="ch-chain-item">
                      {i > 0 && <span className="ch-chain-arrow">→</span>}
                      <TokenFace token={tok} appearance={appearance} size="xs" />
                    </span>
                  ))}
                  <span className="ch-chain-note">
                    （规则：{formatToken(rightPrefix[rightPrefix.length - 1], appearance)} →{" "}
                    {formatToken(rule[rightPrefix[rightPrefix.length - 1]], appearance)}）
                  </span>
                </div>
              </div>,
            )}
          </section>

          {passedHeads && winningAttempt && (
            <div className="ch-pass-banner" role="status">
              <span className="ch-pass-mark">{usedReference ? "✓ 参考解" : "✓ 过关"}</span>
              <span className="ch-pass-text">
                {usedReference ? "参考解：" : "你关掉 "}
                <b className="mono">{formatCombo(passedHeads)}</b>：复制题原目标{" "}
                {formatToken(leftTarget, appearance)} 从{" "}
                <b className="mono">{formatPct(leftBaseSum.targetProb)}</b> 掉到{" "}
                <b className="mono">{formatPct(winningAttempt.leftSum.targetProb)}</b>（第{" "}
                {winningAttempt.leftSum.targetRank} 名，AI 改选{" "}
                {formatToken(winningAttempt.leftSum.top1Token, appearance)}）；顺序题仍选{" "}
                {formatToken(rightTarget, appearance)}（
                <b className="mono">{formatPct(winningAttempt.rightSum.top1Prob)}</b>，第{" "}
                {winningAttempt.rightSum.targetRank} 名）。
              </span>
            </div>
          )}

          {/* -------- Switch bank (blind) — moved earlier for mobile first screen -------- */}
          <section className="ch-deck panel" aria-label="8 个注意力头开关（全盲测）">
            <div className="ch-deck-head">
              <div>
                <span className="panel-kicker">
                  SWITCH BANK · 2 层 × 4 头 · 全盲测（不标注主次、不预设答案）
                </span>
                <div className="ch-deck-sub">
                  点任意开关选择要关掉的注意力头（最多 2 个）；选中后可在每道题「展开序列与注意力光弧」中查看该头真实光弧，或点「查看光弧线索」直达对比。
                </div>
              </div>
              <div className="ch-select-info">
                <span>
                  已选开关：
                  <b className="mono">{selected.length ? selected.join(" + ") : "无"}</b>
                </span>
                {clueHeadActive && <span className="ch-clue-badge">CT 线索：{clueHeadActive}</span>}
                <button
                  type="button"
                  className="ch-clue-open-btn"
                  onClick={() => {
                    setClueOpen(true);
                    logEvent({
                      specimen: "memory",
                      view: "挑战 · 第一轮",
                      action: "点击查看光弧线索",
                      params: { head: clueHeadActive ?? clueHead },
                    });
                  }}
                >
                  <IconEye className="btn-ico" aria-hidden="true" /> 查看光弧线索
                </button>
              </div>
            </div>

            <div className="ch-switch-rows">
              {[0, 1].map((layer) => (
                <div className="ch-switch-row" key={layer}>
                  <span className="ch-layer-label mono">
                    L{layer} · 第 {layer + 1} 层
                  </span>
                  <div className="ch-switches">
                    {[0, 1, 2, 3].map((head) => {
                      const id = `L${layer}H${head}`;
                      const isSel = selected.includes(id);
                      const locked = Boolean(passedHeads);
                      const full = selected.length >= MAX_SWITCHES && !isSel;
                      return (
                        <button
                          key={id}
                          type="button"
                          role="switch"
                          aria-checked={isSel}
                          aria-label={`开关 ${id}（第 ${layer + 1} 层第 ${head + 1} 头）`}
                          className={`ch-switch${isSel ? " is-off" : ""}${locked ? " is-locked" : ""}${
                            full ? " is-full" : ""
                          }`}
                          onClick={() => toggleHead(id)}
                          onMouseEnter={() => setHoverHead(id)}
                          onMouseLeave={() => setHoverHead((prev) => (prev === id ? null : prev))}
                          onFocus={() => setHoverHead(id)}
                          onBlur={() => setHoverHead((prev) => (prev === id ? null : prev))}
                        >
                          <span className="ch-sw-led" aria-hidden="true" />
                          <span className="ch-sw-id mono">{id}</span>
                          <span className="ch-sw-state">{isSel ? "已关闭" : "工作中"}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>

            <div className="ch-deck-foot">
              <div className="ch-hint">
                {hint ? (
                  <span className="ch-hint-warn">{hint}</span>
                ) : passedHeads ? (
                  <span>
                    本关已通关：开关状态已锁定，下面已揭晓全貌；可点右上角「重开挑战」再试别的方案。
                  </span>
                ) : selected.length === 0 ? (
                  <span>先选 1–2 个开关，再点右侧「做实验」；每轮 3 次机会。</span>
                ) : attemptsLeft === 0 ? (
                  <span className="ch-hint-warn">
                    3 次机会已用完：查看下方分层提示或参考解，继续体验第二、三轮。
                  </span>
                ) : duplicateIndex >= 0 ? (
                  <span>
                    这组开关已试过：再点「做实验」不会扣次数，只会高亮历史记录卡。
                  </span>
                ) : (
                  <span>
                    已选 {selected.join(" + ")}，还剩 {attemptsLeft} 次机会：点击「做实验」同时重算两题。
                  </span>
                )}
              </div>
              <button
                type="button"
                className="ch-run-btn"
                onClick={runExperiment}
                disabled={!canExperiment}
              >
                <IconBolt className="btn-ico" aria-hidden="true" /> 做实验
                {selected.length
                  ? duplicateIndex >= 0
                    ? `（已试过 ${selected.join(" + ")} → 看记录）`
                    : `（关 ${selected.join(" + ")}）`
                  : ""}
              </button>
            </div>
          </section>

          {/* -------- 3-attempt log -------- */}
          <section className="ch-log" aria-label="3 次实验记录">
            <div className="ch-log-head">
              <span className="panel-kicker">EXPERIMENT LOG · 3 次机会并排复盘</span>
              <span className="ch-log-count mono">已用 {attempts.length}/{MAX_ATTEMPTS}</span>
            </div>
            <div className="ch-log-grid">
              {[1, 2, 3].map((n) => {
                const att = attempts[n - 1];
                if (!att) {
                  return (
                    <div key={n} className="ch-att is-empty">
                      <div className="ch-att-head">
                        <span className="mono">EXPERIMENT 0{n}</span>
                        <span className="ch-att-tag">未使用</span>
                      </div>
                      <div className="ch-att-empty-text">还剩 {Math.max(0, MAX_ATTEMPTS - attempts.length)} 次实验机会</div>
                    </div>
                  );
                }
                const verdictClass = att.passed ? "ok" : !att.rightOk ? "bad" : "neutral";
                const verdictText = att.passed ? "通过 ✓ 复制错、顺序对" : !att.rightOk ? "顺序题受损" : "复制题仍答对";
                const isHi = highlightedAttempt === n - 1;
                return (
                  <div
                    key={n}
                    id={`ch-att-${n - 1}`}
                    className={`ch-att kind-${verdictClass}${isHi ? " is-highlighted" : ""}`}
                  >
                    <div className="ch-att-head">
                      <span className="mono">EXPERIMENT 0{n}</span>
                      <span className={`ch-att-tag ${verdictClass}`}>{verdictText}</span>
                    </div>
                    <div className="ch-att-heads mono">关 {att.heads.join(" + ")}</div>
                    <div className="ch-att-line">
                      <span className="ch-att-side">复制题</span>
                      目标 <b className="mono">{formatPct(leftBaseSum.targetProb)}</b> →{" "}
                      <b className={`mono${att.leftOk ? "" : " bad"}`}>
                        {formatPct(att.leftSum.targetProb)}
                      </b>
                      （第 {att.leftSum.targetRank} 名）
                      <span className="ch-att-pick">
                        {att.leftOk ? "仍选" : "改选"} {formatToken(att.leftSum.top1Token, appearance)}{" "}
                        {formatPct(att.leftSum.top1Prob)}
                      </span>
                    </div>
                    <div className="ch-att-line">
                      <span className="ch-att-side">顺序题</span>
                      目标 <b className="mono">{formatPct(rightBaseSum.targetProb)}</b> →{" "}
                      <b className={`mono${att.rightOk ? "" : " bad"}`}>
                        {formatPct(att.rightSum.targetProb)}
                      </b>
                      （第 {att.rightSum.targetRank} 名）
                      <span className={`ch-att-pick${att.rightOk ? "" : " bad"}`}>
                        {att.rightOk ? "仍选" : "改选"} {formatToken(att.rightSum.top1Token, appearance)}{" "}
                        {formatPct(att.rightSum.top1Prob)}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>

          <section className="ch-prob-dots panel" aria-label="每次真实提交的原目标概率点列">
            <div className="ch-prob-dots-head">
              <span className="panel-kicker">PROBABILITY DOTS · 每次真实提交的概率点列</span>
              <span className="ch-prob-dots-note mono">仅真实提交 · 重复提交不新增点 · 无装饰曲线</span>
            </div>
            {(["copy", "order"] as const).map((track) => {
              const baseVal = track === "copy" ? leftBaseSum.targetProb : rightBaseSum.targetProb;
              const pts = attempts.map((att) => ({
                label: `第 ${att.index} 次`,
                val: track === "copy" ? att.leftSum.targetProb : att.rightSum.targetProb,
                ok: track === "copy" ? att.leftOk : att.rightOk,
              }));
              const clamp = (v: number) => Math.max(0, Math.min(100, v * 100));
              return (
                <div key={track} className="ch-prob-track-row">
                  <div className="ch-prob-track-head">
                    <span className="ch-prob-track-label">
                      {track === "copy" ? "复制题" : "顺序题"} · 原目标概率
                    </span>
                    <span className="ch-prob-track-vals mono">
                      <span className="is-baseline">基线 {formatPct(baseVal)}</span>
                      {pts.map((p) => (
                        <span key={p.label} className={p.ok ? "is-ok" : "is-bad"}>
                          {p.label} {formatPct(p.val)}
                        </span>
                      ))}
                    </span>
                  </div>
                  <div className="ch-prob-track" aria-hidden="true">
                    <span className="ch-prob-axis" />
                    <span className="ch-prob-scale-tick left">0%</span>
                    <span className="ch-prob-scale-tick mid">50%</span>
                    <span className="ch-prob-scale-tick right">100%</span>
                    <span
                      className="ch-prob-dot is-baseline"
                      style={{ left: `${clamp(baseVal)}%` }}
                      title={`基线 ${formatPct(baseVal)}`}
                    />
                    {pts.map((p, i) => (
                      <span
                        key={p.label}
                        className={`ch-prob-dot is-attempt ${p.ok ? "ok" : "bad"}`}
                        style={{ left: `${clamp(p.val)}%` }}
                        title={`${p.label} ${formatPct(p.val)}`}
                      >
                        <i>{i + 1}</i>
                      </span>
                    ))}
                  </div>
                </div>
              );
            })}
            {attempts.length === 0 && (
              <p className="ch-prob-empty">
                尚无真实提交：提交一次实验后，这里按每次实际概率落点显示点列（只显示真实提交数值，不绘制装饰性波形）。
              </p>
            )}
          </section>

          {!passedHeads && attempts.length >= MAX_ATTEMPTS && (
            <section className="ch-fail-help panel" aria-label="3 次失败后的分层提示">
              <div className="panel-kicker">3 次机会已用完 · 分层提示（不卡关）</div>
              <ul className="ch-hint-tiers">
                <li>
                  <b>提示 1：</b>8 个单头里没有哪个能单独过关——关掉某个头让复制题答错时，顺序题往往也会受伤（例如 L0H2）。
                </li>
                {hintsShown >= 2 && (
                  <li>
                    <b>提示 2：</b>把目光放在第 2 层：复制题靠一组「主头 + 备头」分担，需要同时关掉两者。
                  </li>
                )}
                {hintsShown >= 3 && (
                  <li>
                    <b>提示 3：</b>参考解是 <span className="mono">L1H0 + L1H3</span>；另一个同样有效的双头解是{" "}
                    <span className="mono">L1H1 + L1H3</span>。
                  </li>
                )}
              </ul>
              <div className="ch-fail-actions">
                {hintsShown < 3 && (
                  <button
                    type="button"
                    className="ch-secondary-btn"
                    onClick={() => setHintsShown((n) => Math.min(3, n + 1))}
                  >
                    再看下一层提示（{hintsShown}/3）
                  </button>
                )}
                <button type="button" className="ch-run-btn" onClick={useReferenceSolution}>
                  查看参考解 → 继续体验第二轮复验
                </button>
              </div>
            </section>
          )}

          {passedHeads && (
            <section className="ch-reveal panel" aria-label="通关揭晓与同一批样本复验">
              <div className="ch-reveal-head">
                <div>
                  <span className="panel-kicker">POST-PASS DECONSTRUCTION · 通关后才揭晓</span>
                  <h2 className="ch-reveal-title">刚才发生了什么？还有哪些组合有效？</h2>
                </div>
                <span className="ch-reveal-badge mono">
                  通关方案：{formatCombo(passedHeads)}
                </span>
              </div>

              <div className="ch-reveal-grid">
                <div className="ch-reveal-card">
                  <div className="ch-reveal-card-title">
                    实时遍历 {HEAD_LABELS.length} 个单头 + {reveal.total - HEAD_LABELS.length} 个双头（共{" "}
                    {reveal.total} 组，仅在当前 2 题上算，不阻塞首屏）
                  </div>
                  {reveal.status !== "done" ? (
                    <div className="ch-reveal-loading" aria-live="polite">
                      <div className="ch-progress-bar">
                        <span
                          style={{ width: `${(reveal.progress / Math.max(1, reveal.total)) * 100}%` }}
                        />
                      </div>
                      <span className="mono">
                        正在遍历组合 {reveal.progress}/{reveal.total} …
                      </span>
                    </div>
                  ) : (
                    <>
                      <div className="ch-reveal-big">
                        最少关 <b className="mono">{minSwitches}</b> 个开关，就能让复制题答错、顺序题保住
                      </div>
                      <div className="ch-reveal-line">
                        全 {reveal.total} 组（{HEAD_LABELS.length} 单头 + {reveal.total - HEAD_LABELS.length}{" "}
                        双头）中，共 <b>{passCombos.length}</b> 组有效；达到最少开关数的有{" "}
                        <b>{minPassCombos.length}</b> 组：
                      </div>
                      <ul className="ch-pass-list">
                        {passCombos.map((c) => {
                          const isMine = comboKey(c.heads) === comboKey(passedHeads);
                          return (
                            <li key={c.label} className={isMine ? "is-mine" : ""}>
                              <span className="ch-pass-combo mono">{c.heads.join(" + ")}</span>
                              {isMine && <span className="ch-mine-tag">你的方案</span>}
                              <span className="ch-pass-note">
                                复制题目标 {formatPct(c.leftTargetProb)}（第 {c.leftRank} 名）· 顺序题目标{" "}
                                {formatPct(c.rightTargetProb)}（第 {c.rightRank} 名）
                              </span>
                            </li>
                          );
                        })}
                      </ul>
                      {singlesAllFail && (
                        <div className="ch-reveal-note">
                          8 个单头中，<b>没有单头能同时让复制题答错、顺序题保持正确</b>
                          （例如 L0H2 会让复制题答错，但同时把顺序题也答错，不算过关）；能过关的都是双头组合。
                        </div>
                      )}
                      <div className="ch-next-rounds">
                        <button type="button" className="ch-run-btn" onClick={() => goRound(2)}>
                          进入第二轮：双解押注对决 →
                        </button>
                        <button type="button" className="ch-secondary-btn" onClick={() => goRound(3)}>
                          跳到第三轮：亲手找反例 →
                        </button>
                      </div>
                    </>
                  )}
                </div>

                <div className="ch-reveal-card ch-verify-card">
                  <div className="ch-reveal-card-title">
                    同一批 100 条样本复验 · 浏览器本地推理（Web Worker 后台逐题实算）
                  </div>
                  <p className="ch-reveal-desc">
                    拿你通关的方案（<b className="mono">{formatCombo(passedHeads)}</b>），遍历
                    eval_probes.json 的 {probes.induction_probes.length} 道未见复制题 +{" "}
                    {probes.control_probes.length} 道固定顺序题（每道：基线 + 你的方案，共{" "}
                    {(probes.induction_probes.length + probes.control_probes.length) * 2} 次前向；不卡主线程）。
                    Worker 脚本与静态权重首次加载仍需联网。
                  </p>
                  <button
                    type="button"
                    className="ch-scan-btn"
                    onClick={startScan}
                    disabled={scan.status === "running"}
                  >
                    {scan.status === "running"
                      ? `复验中… 已点亮 ${scanLit}/100`
                      : scan.status === "error"
                        ? "↻ 联网重试"
                        : scan.status === "done"
                          ? "🔬 再验一次（同一方案）"
                          : "🔬 在同一批 100 条样本上复验"}
                  </button>
                  {scan.status === "error" && (
                    <div className="ch-error-line" role="alert">
                      {`复验失败：${scan.error ?? "批量推理 Worker 未能启动"}。已保留你的通关方案；请检查网络后点击「↻ 联网重试」重新初始化 Worker。`}
                    </div>
                  )}
                </div>
              </div>

              {(scan.status === "running" || scan.status === "done") && (
                <div className="ch-scan-result">
                  <div className="ch-scan-labels">
                    <span className="scan-tag">
                      同一批 100 条样本复验（{probes.induction_probes.length}+
                      {probes.control_probes.length} · seed={probes.seed}）
                    </span>
                    <span className="scan-note">
                      {probes.induction_probes.length} 条未见复制题（test_ind 抽样，每条取 j=1 复制点）+{" "}
                      {probes.control_probes.length} 条固定顺序对照（control_exhaustive_288
                      抽样）；全部由浏览器本地推理（纯 TS 引擎）实时计算。
                    </span>
                  </div>
                  {scan.status === "done" && scan.summary && (
                    <div className="ch-scan-summary">
                      <div className="ch-scan-stat">
                        <span className="ch-scan-stat-label">复制题翻错（原本答对的题里）</span>
                        <b className="mono ok">
                          {scan.summary.indFlipped} / {scan.summary.indBaseCorrect}
                        </b>
                        <small>
                          共 {scan.summary.indTotal} 题：{scan.summary.indBaseWrong}{" "}
                          题基线原本未答对（不计入分母），未起效 {scan.summary.indNoEffect} 题
                        </small>
                      </div>
                      <div className="ch-scan-stat">
                        <span className="ch-scan-stat-label">固定顺序对照保住（原本答对的题里）</span>
                        <b className={`mono${scan.summary.ctrlHarmed > 0 ? " warn" : " ok"}`}>
                          {scan.summary.ctrlKept} / {scan.summary.ctrlBaseCorrect}
                        </b>
                        <small>
                          误伤 {scan.summary.ctrlHarmed} 条 · 逐点平均 |Δp|{" "}
                          {scan.summary.ctrlMeanAbsChangePp.toFixed(2)} pp
                        </small>
                      </div>
                      <div className="ch-scan-stat">
                        <span className="ch-scan-stat-label">本批复验耗时</span>
                        <b className="mono">{(scan.summary.elapsedMs / 1000).toFixed(2)} s</b>
                        <small className="mono">
                          {scan.summary.forwardCount} 次前向 · Worker 内实测
                        </small>
                      </div>
                    </div>
                  )}
                  <ProbeScanGrid
                    appearance={appearance}
                    indCells={scan.indCells.length ? scan.indCells : emptyInd}
                    ctrlCells={scan.ctrlCells.length ? scan.ctrlCells : emptyCtrl}
                    running={scan.status === "running"}
                    counterexampleKey={counterexample?.key ?? null}
                    onSelectCell={
                      scan.status === "done" ? (cell) => openDetail(cell, scan.combo) : undefined
                    }
                  />
                  {scan.status === "done" && counterexample && (
                    <button
                      type="button"
                      className="ch-counterexample"
                      onClick={() => openDetail(counterexample.cell, scan.combo)}
                    >
                      <span className="ch-counterexample-tag">
                        {counterexample.kind === "control_harm"
                          ? "真实反例 · 误伤固定顺序对照"
                          : "真实反例 · 方案在这题没起效"}
                      </span>
                      <span className="ch-counterexample-text">
                        {counterexample.kind === "control_harm" ? (
                          <>
                            顺序探针 #{counterexample.cell.index + 1}（
                            {(counterexample.cell as ControlCell).controlId}）有{" "}
                            {(counterexample.cell as ControlCell).flippedPositions.length} 个预测点被改判：最坏位置第{" "}
                            {(counterexample.cell as ControlCell).worstPos + 1} 位，目标{" "}
                            {formatToken((counterexample.cell as ControlCell).worstTargetTok, appearance)}{" "}
                            概率 {formatPct((counterexample.cell as ControlCell).worstBaseProb)} →{" "}
                            {formatPct((counterexample.cell as ControlCell).worstAfterProb)}，AI 改选{" "}
                            {formatToken((counterexample.cell as ControlCell).worstAfterTop1, appearance)}。
                          </>
                        ) : (
                          <>
                            复制探针 #{counterexample.cell.index + 1}（test_idx{" "}
                            {(counterexample.cell as InductionCell).testIdx}）原本答对，关掉方案后仍答对目标（
                            {formatPct((counterexample.cell as InductionCell).baseProb)} →{" "}
                            {formatPct((counterexample.cell as InductionCell).afterProb)}）——方案在这题上没起效。
                          </>
                        )}
                      </span>
                      <span className="ch-counterexample-cta">点击跳进反例详情 →</span>
                    </button>
                  )}
                </div>
              )}

              <details className="ch-official">
                <summary>项目全量基准 · 500 条 test_ind + 288 条穷举对照</summary>
                <div className="ch-fullbase-note">
                  口径更名：项目全量基准。L1H1+L1H3：本方案暂无全量统计（仅参与「同一批 100 条样本复验」）。
                </div>
                <OfficialTables probes={probes} />
              </details>
            </section>
          )}
        </>
      )}

      {round === 2 && passedHeads && (
        <section className="ch-round-panel" aria-label="第二轮 双解押注对决">
          <div className="ch-round-hero">
            <div className="ch-kicker mono">ROUND 02 · DUAL-SOLUTION BET</div>
            <h2 className="ch-title">双解押注对决：单题更稳的那组，换一批样本还稳吗？</h2>
            <p className="ch-mission">
              单题 99.99% 很稳？换同一批 100 条样本，现场分辨“单题巧合”与“更稳的规律”；两组有效解单题都能过关，第二组甚至更保得住「礼物」，你押哪组更稳？
            </p>
          </div>

          <div className="duel-solutions">
            {solutionEvals.map((s) => (
              <article key={s.key} className={`duel-solution-card${s.key === "B" ? " is-better-single" : ""}`}>
                <div className="duel-solution-head">
                  <span className="duel-solution-name mono">{s.name}</span>
                  <span className="duel-solution-tag">单题：顺序题保住礼物</span>
                </div>
                <div className="duel-solution-body">
                  <div>
                    <span className="duel-metric-label">顺序题目标 {formatToken(rightTarget, appearance)}</span>
                    <b className="mono duel-metric-val ok">
                      {formatPct(s.eval.rightTargetProb)}
                    </b>
                    <span className="duel-metric-sub">第 {s.eval.rightRank} 名</span>
                  </div>
                  <div>
                    <span className="duel-metric-label">复制题目标 {formatToken(leftTarget, appearance)}</span>
                    <b className="mono duel-metric-val bad">
                      {formatPct(s.eval.leftTargetProb)}
                    </b>
                    <span className="duel-metric-sub">第 {s.eval.leftRank} 名</span>
                  </div>
                </div>
              </article>
            ))}
          </div>

          {!bet ? (
            <div className="duel-bet-panel panel">
              <div className="panel-kicker">
                你的押注 · 押完立即在浏览器本地推理（Web Worker）里复用同批基线运行两组
              </div>
              <p className="duel-bet-question">
                单题里更保得住礼物的第二组（L1H1+L1H3），换「同一批 100 条样本」你押哪组更稳？
              </p>
              <div className="duel-bet-btns">
                <button type="button" className="duel-bet-btn a" onClick={() => placeBet("A")}>
                  押 L1H0 + L1H3
                </button>
                <button type="button" className="duel-bet-btn b" onClick={() => placeBet("B")}>
                  押 L1H1 + L1H3
                </button>
              </div>
            </div>
          ) : (
            <>
              <div className="duel-bet-made">
                <span>
                  已押注：<b className="mono">{bet === "A" ? "L1H0 + L1H3" : "L1H1 + L1H3"}</b>
                </span>
                <span className="mono">同一批 100 条样本复验 · 基线共用</span>
                {duelA.status === "running" || duelB.status === "running" ? (
                  <span className="duel-running">
                    {duelReveal.replaying ? "复看亮灯中…" : "Worker 正在逐格亮灯…"}
                  </span>
                ) : null}
              </div>

              {duelFailed && (
                <div className="duel-error-banner" role="alert">
                  <span className="duel-error-msg">
                    批量推理 Worker 加载失败：{duelError ?? "未能启动 Worker（可能弱网或断网）"}
                    。已保留你的押注，请检查网络后重试。
                  </span>
                  <button type="button" className="worker-retry-btn" onClick={retryDuel}>
                    ↻ 联网重试
                  </button>
                </div>
              )}

              {!duelFailed && (
              <div className="duel-reveal-controls" role="group" aria-label="逐格亮灯控制">
                <div className="duel-progress">
                  <span className="duel-progress-label">
                    {duelReveal.replaying ? "复看亮灯进度（不重算）" : "逐格亮灯进度"}
                  </span>
                  <span className="duel-progress-bar" aria-hidden="true">
                    <i style={{ width: `${(duelReveal.lit / DUEL_TOTAL) * 100}%` }} />
                  </span>
                  <b className="mono">
                    {duelReveal.lit} / {DUEL_TOTAL}
                  </b>
                </div>
                {duelReveal.lit < DUEL_TOTAL ? (
                  <button type="button" className="duel-ctrl-btn" onClick={skipDuelLighting}>
                    ⏭ 跳过动画直看最终结果
                  </button>
                ) : duelABDone ? (
                  <button
                    type="button"
                    className="duel-ctrl-btn"
                    onClick={replayDuelLighting}
                    disabled={duelReveal.playing}
                  >
                    ▶ 复看亮灯过程（重放已算出的 100 格）
                  </button>
                ) : (
                  <span className="duel-settling mono">已跳过动画，等待 Worker 完成真实结算…</span>
                )}
                {duelReveal.replaying && duelReveal.lit < DUEL_TOTAL && (
                  <span className="duel-replaying-tag mono">复看中：重放已算出的 100 格，不重复计算</span>
                )}
              </div>
              )}

              <div className="duel-grid-wrap">
                {(["A", "B"] as DuelSlot[]).map((slot) => {
                  const st = slot === "A" ? duelA : duelB;
                  const name = slot === "A" ? "L1H0 + L1H3" : "L1H1 + L1H3";
                  const litCount = duelReveal.lit;
                  const indVisible = st.indCells.map((c, i) =>
                    i < Math.min(litCount, N_PROBES) ? c : null,
                  );
                  const ctrlVisible = st.ctrlCells.map((c, i) =>
                    N_PROBES + i < litCount ? c : null,
                  );
                  const settled = litCount >= DUEL_TOTAL;
                  const indLit = indVisible.filter(Boolean) as InductionCell[];
                  const ctrlLit = ctrlVisible.filter(Boolean) as ControlCell[];
                  const indBase =
                    settled && st.summary
                      ? st.summary.indBaseCorrect
                      : indLit.filter((c) => c.baseOk).length;
                  const indFlip =
                    settled && st.summary
                      ? st.summary.indFlipped
                      : indLit.filter((c) => c.flipped).length;
                  const indNo =
                    settled && st.summary
                      ? st.summary.indNoEffect
                      : indLit.filter((c) => c.baseOk && c.afterOk).length;
                  const ctrlBase =
                    settled && st.summary
                      ? st.summary.ctrlBaseCorrect
                      : ctrlLit.filter((c) => c.baseAllOk).length;
                  const ctrlKept =
                    settled && st.summary
                      ? st.summary.ctrlKept
                      : ctrlLit.filter((c) => c.kept).length;
                  const ctrlHarmed =
                    settled && st.summary
                      ? st.summary.ctrlHarmed
                      : ctrlLit.filter((c) => c.baseAllOk && !c.kept).length;
                  const running =
                    st.status === "running" ||
                    (!settled && st.status !== "error" && st.status !== "cancelled");
                  return (
                    <article key={slot} className={`duel-row-card${bet === slot ? " is-bet" : ""}`}>
                      <div className="duel-row-head">
                        <span className="duel-row-title mono">
                          方案 {slot} · {name}
                        </span>
                        <span className="duel-row-status mono">
                          {duelReveal.playing
                            ? `${duelReveal.replaying ? "复看亮灯中" : "逐格亮灯中"} ${litCount}/100`
                            : !settled
                              ? `等待亮灯 ${litCount}/100`
                              : st.status === "running"
                                ? "已跳过亮灯 · Worker 真实结算中…"
                                : st.status === "done"
                                  ? `完成 ${st.summary ? (st.summary.elapsedMs / 1000).toFixed(2) : "0.00"} s`
                                  : st.status === "error"
                                    ? "失败（见上方重试）"
                                    : "待运行"}
                        </span>
                      </div>
                      <div className="duel-denoms">
                        <span className="duel-denom-chip">
                          复制题翻错 <b className="mono ok">{indFlip}</b> /{" "}
                          <b className="mono">{indBase || "…"}</b>
                          <small>分母=原本答对的复制题</small>
                        </span>
                        <span className="duel-denom-chip">
                          顺序题保住 <b className="mono ok">{ctrlKept}</b> /{" "}
                          <b className="mono">{ctrlBase || "…"}</b>
                          <small>分母=原本答对的顺序题</small>
                        </span>
                        <span className="duel-denom-sub mono">
                          {settled ? "" : "亮灯中按已点亮实时累计 · "}
                          复制题未起效 {indNo} · 顺序题误伤 {ctrlHarmed}
                        </span>
                      </div>
                      <div className="duel-lamp-block">
                        <span className="duel-lamp-label">复制题（50 条）</span>
                        <DuelLamps cells={indVisible} kind="induction" running={running} />
                      </div>
                      <div className="duel-lamp-block">
                        <span className="duel-lamp-label">顺序题（50 条）</span>
                        <DuelLamps cells={ctrlVisible} kind="control" running={running} />
                      </div>
                    </article>
                  );
                })}
              </div>

              {duelCompare && (
                <div className={`duel-verdict panel${duelCompare.winner === bet ? " is-win" : " is-lose"}`}>
                  <div className="duel-verdict-title">
                    {duelCompare.winner === "tie"
                      ? "两组在这批样本上打平"
                      : duelCompare.winner === bet
                        ? "你押对了！"
                        : "这次押错了——看逐格亮灯的真实差距"}
                  </div>
                  <div className="duel-verdict-body">
                    <p>
                      <b>同一批 100 条样本复验</b>（与基线共用同一批 100 条样本）：方案 A「L1H0+L1H3」复制题翻错{" "}
                      <b className="mono">{duelA.summary!.indFlipped}/{duelA.summary!.indBaseCorrect}</b>、顺序题保住{" "}
                      <b className="mono">{duelA.summary!.ctrlKept}/{duelA.summary!.ctrlBaseCorrect}</b>；方案 B
                      「L1H1+L1H3」复制题翻错{" "}
                      <b className="mono">{duelB.summary!.indFlipped}/{duelB.summary!.indBaseCorrect}</b>、顺序题保住{" "}
                      <b className="mono">{duelB.summary!.ctrlKept}/{duelB.summary!.ctrlBaseCorrect}</b>。
                      两项分母独立：复制题分母是同批 50 条里基线原本答对的题数，顺序题分母同理。
                    </p>
                    <p className="duel-verdict-note">
                      单题里更保礼物的 L1H1+L1H3（
                      {formatPct(solutionEvals.find((s) => s.key === "B")?.eval.rightTargetProb ?? 0)} vs{" "}
                      {formatPct(solutionEvals.find((s) => s.key === "A")?.eval.rightTargetProb ?? 0)}
                      ）并没有在整批样本上更稳——样本量放大后，方案 A 两项都领先。这正是「单题更稳 ≠ 整批更稳」。
                    </p>
                  </div>
                  {contrastCandidate && (
                    <button
                      type="button"
                      className="duel-contrast-btn"
                      onClick={() => {
                        setContrast(contrastCandidate);
                        logEvent({
                          specimen: "memory",
                          view: "挑战 · 第二轮",
                          action: "查看两方案表现相反的真实样本",
                          sample: `${contrastCandidate.track} probe_idx ${contrastCandidate.probeIdx}`,
                        });
                      }}
                    >
                      🔍 查看 1 条两方案表现相反的真实样本 → 点击复盘
                    </button>
                  )}
                </div>
              )}
            </>
          )}

          <details className="ch-official">
            <summary>项目全量基准 · 500 条 test_ind + 288 条穷举对照</summary>
            <div className="ch-fullbase-note">
              口径更名：项目全量基准。L1H1+L1H3 目前只有「同一批 100 条样本复验」，本方案暂无全量统计。
            </div>
            <OfficialTables probes={probes} />
          </details>
        </section>
      )}

      {round === 3 && passedHeads && (
        <section className="ch-round-panel" aria-label="第三轮 亲手找出反例">
          <div className="ch-round-hero">
            <div className="ch-kicker mono">ROUND 03 · FIND THE COUNTEREXAMPLE BY HAND</div>
            <h2 className="ch-title">亲手找出反例：双关方案在哪一步误伤顺序题？</h2>
            <p className="ch-mission">
              科学实验铁律：别凭一道题下“绝对有效”的结论——亲手找出连第一组方案也会失手的反例。下面是顺序探针 #{r3Probe.probe_idx + 1}（<span className="mono">{r3Probe.control_id}</span>）：拖动预测位置滑块，从「原模型」切到「双关 L1H0+L1H3」，找出原模型答对、双关方案却改错的那一步。
            </p>
          </div>

          <div className="ch-r3-panel panel">
            <div className="ch-r3-controls">
              <label className="ch-r3-slider-wrap">
                <span className="ch-r3-slider-label">
                  预测位置滑块：<b>读至第 {r3Read} 个图案，预测第 {r3Read + 1} 个</b>
                </span>
                <input
                  type="range"
                  className="ch-r3-slider"
                  min={1}
                  max={r3Tokens.length - 1}
                  step={1}
                  value={r3Read}
                  onChange={(e) => onChangeR3Read(Number(e.target.value))}
                  aria-label="预测位置滑块：读至第几个图案"
                  aria-valuetext={`读至第 ${r3Read} 个图案，预测第 ${r3Read + 1} 个`}
                />
                <div className="ch-r3-scale mono" aria-hidden="true">
                  <span>读至第 1 个</span>
                  <span>第 21 步（读 21 猜 22）</span>
                  <span>读至第 {r3Tokens.length - 1} 个</span>
                </div>
              </label>
              <div className="ch-r3-modes" role="group" aria-label="模型切换">
                <button
                  type="button"
                  className={`ch-r3-mode${r3Mode === "base" ? " on" : ""}`}
                  aria-pressed={r3Mode === "base"}
                  onClick={() => setR3Mode("base")}
                >
                  原模型
                </button>
                <button
                  type="button"
                  className={`ch-r3-mode${r3Mode === "dual" ? " on" : ""}`}
                  aria-pressed={r3Mode === "dual"}
                  onClick={() => setR3Mode("dual")}
                >
                  双关 L1H0+L1H3
                </button>
              </div>
            </div>

            <div className="ch-r3-sequence-head">
              <span className="mono">
                读至第 {r3Read} 个图案，预测第 {r3Read + 1} 个（横向滑动可查看整段）
              </span>
              <span className="mono">target = rule[第 {r3Read} 位] = {formatToken(r3Truth, appearance)}</span>
            </div>
            <ScrollSequence
              tokens={r3Tokens}
              predPos={r3PredPos}
              appearance={appearance}
              ariaLabel={`第三轮反例序列，读至第 ${r3Read} 个图案，预测第 ${r3Read + 1} 个`}
            />

            <div className="ch-r3-compare">
              <article className={`ch-r3-readout-card${r3Mode === "base" ? " is-active" : ""}`}>
                <div className="ch-r3-readout-head">
                  <span>原模型</span>
                  <span className="ch-r3-mode-tag">完整模型</span>
                </div>
                <div className="ch-r3-pred">
                  <TokenFace token={r3BaseTop.token} appearance={appearance} size="md" />
                  <b className="mono">{formatPct(r3BaseTop.prob)}</b>
                  <span className="ch-r3-rank">第 1 名</span>
                </div>
                <div className="ch-r3-sub">
                  真值 {formatToken(r3Truth, appearance)} 概率{" "}
                  <b className="mono">{formatPct(r3BaseTruthProb)}</b> ·{" "}
                  {r3BaseTop.token === r3Truth ? "答对" : "答错"}
                </div>
              </article>
              <article className={`ch-r3-readout-card${r3Mode === "dual" ? " is-active" : ""}`}>
                <div className="ch-r3-readout-head">
                  <span>双关 L1H0 + L1H3</span>
                  <span className="ch-r3-mode-tag cut">z_h 零消融</span>
                </div>
                <div className="ch-r3-pred">
                  <TokenFace token={r3DualTop.token} appearance={appearance} size="md" />
                  <b className="mono">{formatPct(r3DualTop.prob)}</b>
                  <span className="ch-r3-rank">第 1 名</span>
                </div>
                <div className="ch-r3-sub">
                  真值 {formatToken(r3Truth, appearance)} 概率{" "}
                  <b className="mono">{formatPct(r3DualTruthProb)}</b> ·{" "}
                  {r3DualTop.token === r3Truth ? "答对" : "答错"}
                </div>
              </article>
            </div>

            {r3Caught && (
              <div className="ch-r3-caught" role="status">
                <div className="ch-r3-caught-title">
                  🎯 抓到反例！第 21 步（读至第 21 个图案，预测第 22 个）
                </div>
                <div className="ch-r3-evidence-grid">
                  <div className="ch-r3-ev-item is-id">
                    <span className="ch-r3-ev-cap">题目编号</span>
                    <b className="ch-r3-ev-value mono">
                      #{r3Probe.probe_idx + 1} · {r3Probe.control_id}
                    </b>
                    <small>固定顺序对照探针（批量抽查样本）</small>
                  </div>
                  <div className="ch-r3-ev-item is-base">
                    <span className="ch-r3-ev-cap">原预测（完整模型）</span>
                    <b className="ch-r3-ev-value">
                      <TokenFace token={r3BaseTop.token} appearance={appearance} size="sm" />
                      <span className="mono">{formatPct(r3BaseTop.prob)}</span>
                    </b>
                    <small>
                      原模型第 22 步答对：{formatToken(r3BaseTop.token, appearance)} 排第 1 名
                    </small>
                  </div>
                  <div className="ch-r3-ev-item is-dual">
                    <span className="ch-r3-ev-cap">干预后预测（关 L1H0 + L1H3）</span>
                    <b className="ch-r3-ev-value">
                      {formatToken(r3Truth, appearance)}{" "}
                      <span className="mono">{formatPct(r3DualTruthProb)}</span>
                      <span className="ch-r3-ev-arrow">→</span>
                      改选 {formatToken(r3DualTop.token, appearance)}{" "}
                      <span className="mono">{formatPct(r3DualTop.prob)}</span>
                    </b>
                    <small>
                      原目标 {formatToken(r3Truth, appearance)} 从 {formatPct(r3BaseTruthProb)} 跌到{" "}
                      {formatPct(r3DualTruthProb)}
                    </small>
                  </div>
                  <div className="ch-r3-ev-item is-denom">
                    <span className="ch-r3-ev-cap">分母口径</span>
                    <b className="ch-r3-ev-value">
                      {r3ControlStats
                        ? `基线原本答对的 ${r3ControlStats.total} 条固定顺序对照中 ${r3ControlStats.harmed} 条失守之一`
                        : `正在实时核对 ${probes.control_probes.length} 条固定顺序对照样本…`}
                    </b>
                    <small>
                      与双解押注使用同一批固定种子抽样；分母仅计基线原本答对的顺序题
                    </small>
                  </div>
                </div>
                <div className="ch-r3-caught-body">
                  原模型答对 {formatToken(r3BaseTop.token, appearance)} {formatPct(r3BaseTop.prob)}
                  ；关掉 L1H0+L1H3 后，原目标 {formatToken(r3Truth, appearance)} 只剩{" "}
                  <b className="mono">{formatPct(r3DualTruthProb)}</b>，AI 改选{" "}
                  <b>
                    {formatToken(r3DualTop.token, appearance)} {formatPct(r3DualTop.prob)}
                  </b>
                  。
                </div>
                <p className="ch-r3-caught-scope">
                  “单条反例足以推翻‘永远不受影响’，但不是总体规律。” 同批固定顺序对照有{" "}
                  {r3ControlStats
                    ? `${r3ControlStats.total - r3ControlStats.harmed}/${r3ControlStats.total}`
                    : "—/—"}{" "}
                  整条仍答对。
                </p>
              </div>
            )}

            <div className="ch-r3-actions">
              <button type="button" className="ch-run-btn" onClick={sendR3ToResearch}>
                🎛 带这条输入去自由研究（pred_pos={r3PredPos}）
              </button>
              {r3Read !== R3_STEP_READ && (
                <button
                  type="button"
                  className="ch-secondary-btn"
                  onClick={() => onChangeR3Read(R3_STEP_READ)}
                >
                  直接跳到第 21 步
                </button>
              )}
            </div>
          </div>
        </section>
      )}

      {clueOpen && (
        <ClueModal
          head={clueHeadActive ?? clueHead}
          onHeadChange={(h) => {
            setClueHead(h);
            setHoverHead(null);
          }}
          leftCase={leftCase}
          rightCase={rightCase}
          leftRes={leftRes}
          rightRes={rightRes}
          appearance={appearance}
          onClose={() => setClueOpen(false)}
        />
      )}

      {detail && (
        <ProbeDetailModal
          detail={detail}
          probes={probes}
          rule={rule}
          engine={engine}
          appearance={appearance}
          onClose={() => setDetail(null)}
        />
      )}

      {contrast && (
        <ContrastModal
          track={contrast.track}
          probeIdx={contrast.probeIdx}
          probes={probes}
          rule={rule}
          engine={engine}
          appearance={appearance}
          onClose={() => setContrast(null)}
        />
      )}
    </main>
  );
}
