import { useEffect, useMemo, useState } from "react";

import { parseHeadLabel } from "../engine";
import type { ForwardOptions, ForwardResult, ModelMetaLike, NeuroScalpelEngine } from "../engine";
import type { ResultSummary } from "../lib/analysis";
import { attentionWeights, formatPct, formatSignedPp, summarize } from "../lib/analysis";
import type { HeadVisualState, RepeatPattern, SceneCase } from "../lib/scene";
import { HEADS, parseHeadId } from "../lib/scene";
import type { TokenAppearance } from "../lib/tokens";
import { formatToken } from "../lib/tokens";
import { TokenStrip } from "./TokenStrip";
import { CircuitDiagram } from "./CircuitDiagram";
import { TokenFace } from "./TokenFace";

interface ProLabProps {
  engine: NeuroScalpelEngine;
  mainCase: SceneCase;
  appearance: TokenAppearance;
  meta: ModelMetaLike;
  repeat: RepeatPattern | null;
  baselineSummary: ResultSummary;
  runForward: (tokens: readonly number[], options?: ForwardOptions) => ForwardResult;
  beginAction: () => void;
  finishAction: () => void;
}

function barWidth(prob: number): string {
  return `${Math.max(0.8, Math.min(100, prob * 100))}%`;
}

export function ProLab({
  engine,
  mainCase,
  appearance,
  meta,
  repeat,
  baselineSummary,
  runForward,
  beginAction,
  finishAction,
}: ProLabProps) {
  const predPos = mainCase.pred_pos;
  const targetTok = mainCase.target_tok;
  const cleanTokens = mainCase.tokens_clean;

  const [result, setResult] = useState<ForwardResult | null>(null);
  const [ablatedIds, setAblatedIds] = useState<string[]>([]);
  const [hoverHead, setHoverHead] = useState<string | null>(null);
  const [pinnedHead, setPinnedHead] = useState<string | null>("L1H3");

  useEffect(() => {
    const res = runForward(cleanTokens);
    setResult(res);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [engine, cleanTokens, runForward]);

  const summary = useMemo(() => {
    if (!result) return null;
    return summarize(result, predPos, targetTok, engine.config.vocab_size);
  }, [result, predPos, targetTok, engine.config.vocab_size]);

  const activeHeadId = hoverHead ?? pinnedHead;
  const activeHead = useMemo(() => (activeHeadId ? parseHeadId(activeHeadId) : null), [activeHeadId]);
  const activeIsCut = activeHeadId ? ablatedIds.includes(activeHeadId) : false;

  const headStates: Record<string, HeadVisualState> = {};
  for (const h of HEADS) {
    headStates[h.id] = ablatedIds.includes(h.id) ? "cut" : "normal";
  }

  const toggleHead = (id: string) => {
    beginAction();
    const next = ablatedIds.includes(id)
      ? ablatedIds.filter((x) => x !== id)
      : [...ablatedIds, id];
    const zeroHeads = next.map((h) => parseHeadLabel(h));
    const res = runForward(cleanTokens, { zeroHeads });
    setAblatedIds(next);
    setPinnedHead(id);
    setResult(res);
    finishAction();
  };

  const restore = () => {
    if (ablatedIds.length === 0) return;
    beginAction();
    const res = runForward(cleanTokens);
    setAblatedIds([]);
    setResult(res);
    finishAction();
  };

  let arcCaption = "悬停任意头 → 显示真实注意力弧线";
  let attnRows: Array<{ pos: number; weight: number; token: number }> = [];
  if (result && activeHead && activeHeadId) {
    const weights = attentionWeights(result, activeHead.layer, activeHead.head, predPos, predPos);
    const sorted = [...weights].sort((a, b) => b.weight - a.weight || a.pos - b.pos);
    const top = sorted.slice(0, 3);
    arcCaption =
      `${activeHeadId} @ pred_pos=${predPos} · 注意力最高 → ` +
      top
        .map((t) => `pos ${t.pos} ${formatToken(cleanTokens[t.pos], appearance)} ${formatPct(t.weight)}`)
        .join(" · ");
    attnRows = sorted.slice(0, 5).map((w) => ({
      pos: w.pos,
      weight: w.weight,
      token: cleanTokens[w.pos],
    }));
  }

  const modelInfo = meta.model as unknown as { params?: number };
  const modelParams = typeof modelInfo.params === "number" ? modelInfo.params : 73504;

  if (!result || !summary) {
    return (
      <main className="pro-wrap">
        <div className="panel loading-panel">
          <div className="loading-title">正在计算专业视图实时读数…</div>
        </div>
      </main>
    );
  }

  const deltaPp = (summary.targetProb - baselineSummary.targetProb) * 100;
  const top1IsTarget = summary.top1Token === targetTok;
  const inTop5 = summary.top5.some((e) => e.token === targetTok);

  return (
    <main className="pro-wrap" aria-label="专业视图">
      <div className="pro-banner">
        <div className="pro-banner-text">
          <div className="pro-kicker">专业视图 · 自由解剖台</div>
          <div className="pro-sub mono">
            case {mainCase.case_id} · source {mainCase.source ?? "dev_ind"} · j={mainCase.j ?? "—"} ·
            pred_pos={predPos} → target_pos={predPos + 1} · 目标{" "}
            {formatToken(targetTok, appearance)}
          </div>
        </div>
        <div className={`pro-state ${ablatedIds.length === 0 ? "normal" : "cut"}`}>
          {ablatedIds.length === 0 ? "完整模型" : `已关闭 ${ablatedIds.join(" + ")}`}
        </div>
      </div>

      <div className="pro-grid">
        <div className="pro-left">
          <TokenStrip
            cleanTokens={cleanTokens}
            predPos={predPos}
            appearance={appearance}
            repeat={repeat}
            showRepeatBrackets={true}
            dimBackground={true}
            attentionPrimary={result}
            headRef={activeHead}
            arcSemantic={activeIsCut ? "cut" : "normal"}
            arcAriaLabel={`头 ${activeHeadId ?? ""} 在 pred_pos=${predPos} 的注意力弧线`}
            headerLeft={
              <span className="mono">
                前缀条 · pred_pos={predPos} · 仅渲染前 {predPos + 1} 词元 + [ ? ] 槽
              </span>
            }
            headerRight={<span className="mono">{arcCaption}</span>}
            footer={
              <div className="pattern-summary">
                <span className="ps-label">技术注记</span>
                <span className="ps-body">
                  悬停任意头节点查看该头在 pred_pos={predPos} 的真实注意力弧线；点击节点自由开关该头的
                  z_h（零消融作用于 W_O 之前，b_O 保留）。
                </span>
              </div>
            }
          />

          <CircuitDiagram
            headStates={headStates}
            activeHeadId={activeHeadId}
            ablatedIds={ablatedIds}
            onHoverHead={setHoverHead}
            onToggleHead={toggleHead}
            onRestore={restore}
          />
        </div>

        <aside className="pro-right">
          <section className="panel pro-readout" aria-label="实时技术读数">
            <div className="panel-head">
              <span className="panel-kicker">实时技术读数 · softmax @ pred_pos={predPos}</span>
              <span className="panel-meta mono">live</span>
            </div>
            <div className="pro-target-line">
              <span>目标词元</span>
              <span className="pro-target-badge">
                <TokenFace token={targetTok} appearance={appearance} size="sm" />
              </span>
            </div>
            <div className="pro-big-row">
              <span className={`pro-big ${top1IsTarget ? "ok" : "cut"}`}>
                {formatPct(summary.targetProb)}
              </span>
              <span className={`rank-badge ${summary.targetRank === 1 ? "ok" : "cut"}`}>
                第 {summary.targetRank} 名
              </span>
              {ablatedIds.length > 0 && (
                <span className="delta-chip cut">{formatSignedPp(deltaPp)} vs 基线</span>
              )}
            </div>
            <div className="pro-sub-line mono">
              Top-1：{formatToken(summary.top1Token, appearance)} · {formatPct(summary.top1Prob)}
            </div>
            <div className="pro-sub-line mono">
              zero_heads = [{ablatedIds.join(", ")}] · z_h=0（W_O 前，b_O 保留）
            </div>
          </section>

          <section className="panel pro-top5" aria-label="Top-5 概率与排名">
            <div className="panel-head">
              <span className="panel-kicker">Top-5 概率与排名</span>
              <span className="panel-meta mono">softmax @ pred_pos={predPos}</span>
            </div>
            <div className="top5-list">
              {summary.top5.map((entry) => {
                const isTarget = entry.token === targetTok;
                const cls = [
                  "top5-row",
                  entry.rank === 1 ? "is-top1" : "",
                  isTarget ? "is-target" : "",
                ]
                  .filter(Boolean)
                  .join(" ");
                return (
                  <div key={`${entry.rank}-${entry.token}`} className={cls}>
                    <span className="t5-rank">#{entry.rank}</span>
                    <span className="t5-token">
                      <TokenFace token={entry.token} appearance={appearance} size="sm" />
                    </span>
                    <span className="t5-track">
                      <span
                        className={isTarget ? "t5-bar target" : "t5-bar"}
                        style={{ width: barWidth(entry.prob) }}
                      />
                    </span>
                    <span className="t5-prob mono">{formatPct(entry.prob)}</span>
                  </div>
                );
              })}
              {!inTop5 && (
                <div className="top5-row is-target appended">
                  <span className="t5-rank">#{summary.targetRank}</span>
                  <span className="t5-token">
                    <TokenFace token={targetTok} appearance={appearance} size="sm" />
                  </span>
                  <span className="t5-track">
                    <span
                      className="t5-bar target"
                      style={{ width: barWidth(summary.targetProb) }}
                    />
                  </span>
                  <span className="t5-prob mono">{formatPct(summary.targetProb)}</span>
                </div>
              )}
            </div>
          </section>

          <section className="panel pro-attn" aria-label="注意力权重">
            <div className="panel-head">
              <span className="panel-kicker">
                注意力权重 · {activeHeadId ?? "—"} @ pred_pos={predPos}
              </span>
              <span className="panel-meta mono">
                Σ keys 0..{predPos} = 1
              </span>
            </div>
            {attnRows.length > 0 ? (
              <div className="attn-list">
                {attnRows.map((row) => (
                  <div key={row.pos} className="attn-row">
                    <span className="attn-pos mono">pos {row.pos}</span>
                    <span className="attn-token">
                      <TokenFace token={row.token} appearance={appearance} size="sm" />
                    </span>
                    <span className="attn-track">
                      <span
                        className="attn-bar"
                        style={{ width: barWidth(row.weight) }}
                      />
                    </span>
                    <span className="attn-val mono">{formatPct(row.weight)}</span>
                  </div>
                ))}
              </div>
            ) : (
              <div className="pro-sub-line">悬停任意头查看注意力权重。</div>
            )}
          </section>

          <section className="panel pro-meta" aria-label="模型与样例技术信息">
            <div className="pro-meta-line">
              <b>模型</b> {meta.model.n_layers}L × {meta.model.n_heads}H · d_model={meta.model.d_model} ·
              d_ff={meta.model.d_ff} · {modelParams.toLocaleString("en-US")} params · seed=
              {meta.seed ?? 1337} · {meta.steps ?? 60000} steps
            </div>
            <div className="pro-meta-line">
              <b>样例</b> {mainCase.case_id}（{mainCase.source ?? "dev_ind"}）· j={mainCase.j ?? "—"} ·
              pred_pos={predPos} = target_pos {predPos + 1} − 1 · 目标{" "}
              {formatToken(targetTok, appearance)}
            </div>
            <div className="pro-meta-line">
              <b>干预</b> zero ablation / activation patching 均在 z_h（W_O 之前）作用于 pred_pos；
              当前仅做零消融，点击头节点即时重算。
            </div>
          </section>
        </aside>
      </div>
    </main>
  );
}
