import { useEffect, useMemo, useState } from "react";

import type { LoadedClockAssets } from "../engine/clockAssets";
import type { ClockEval, ClockMatrixResult } from "../lib/clock";
import {
  CLOCK_MOD,
  clockTarget,
  clockTokens,
  computeClockMatrix,
  evalClock,
  formatClockPct,
  zeroHeadsOption,
} from "../lib/clock";
import { useReportLog } from "../lib/report";
import { ClockDial } from "./ClockDial";
import { ClockMatrix } from "./ClockMatrix";
import type { ClockMatrixCellView } from "./ClockMatrix";

interface ClockResearchProps {
  clock: LoadedClockAssets;
}

type Condition = "full" | "L0H0" | "L0H1" | "L0H2" | "L0H3";
const CONDITIONS: Array<{ id: Condition; label: string }> = [
  { id: "full", label: "完整模型" },
  { id: "L0H0", label: "关 L0H0" },
  { id: "L0H1", label: "关 L0H1" },
  { id: "L0H2", label: "关 L0H2" },
  { id: "L0H3", label: "关 L0H3" },
];

function conditionHead(cond: Condition): string | null {
  return cond === "full" ? null : cond;
}

function headLabel(cond: Condition): string {
  return cond === "full" ? "完整模型" : `关 ${cond}`;
}

function CellPopup({
  clock,
  condition,
  a,
  b,
  onClose,
}: {
  clock: LoadedClockAssets;
  condition: Condition;
  a: number;
  b: number;
  onClose: () => void;
}) {
  const late = clock.late.engine;
  const truth = clockTarget(a, b);
  const opts = zeroHeadsOption(conditionHead(condition));
  const baseRes = late.forward(clockTokens(a, b));
  const curRes = condition === "full" ? baseRes : late.forward(clockTokens(a, b), opts);
  const baseEval: ClockEval = evalClock(late, a, b, baseRes);
  const curEval: ClockEval = evalClock(late, a, b, curRes);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-panel clock-cell-modal" role="dialog" aria-modal="true" aria-labelledby="clock-cell-title">
        <div className="modal-head">
          <div>
            <div className="modal-kicker">CELL DETAIL · step 30000 实时重算</div>
            <h2 id="clock-cell-title">
              格子 ({a}, {b}) · {a} + {b} ≡ {truth}（mod 23）
            </h2>
          </div>
          <button type="button" className="modal-close" onClick={onClose} aria-label="关闭格子详情">
            ×
          </button>
        </div>
        <div className="modal-body">
          <div className="clock-cell-compare">
            <article className="clock-cell-side base">
              <div className="clock-cell-side-title">原预测 · 完整模型</div>
              <div className="clock-cell-pred">
                <b className="mono">{baseEval.pred}</b>
                <span>{formatClockPct(baseEval.prob)}</span>
                <span className={`clock-cell-ok${baseEval.correct ? " ok" : " bad"}`}>
                  {baseEval.correct ? "答对" : "答错"}
                </span>
              </div>
              <div className="clock-cell-sub mono">
                合法概率质量 Σp[0..22] = {formatClockPct(baseEval.legalMass)}
              </div>
              <div className="clock-top3">
                <span className="clock-top3-label">Top-3 概率（32 词表 softmax）</span>
                {baseEval.top3.map((t) => (
                  <div key={t.token} className="clock-top3-row">
                    <span className="mono">#{t.rank}</span>
                    <b className="mono">{t.token}</b>
                    <span className="clock-top3-bar">
                      <i style={{ width: `${Math.max(1, t.prob * 100)}%` }} />
                    </span>
                    <span className="mono">{formatClockPct(t.prob)}</span>
                  </div>
                ))}
              </div>
            </article>
            <article className="clock-cell-side current">
              <div className="clock-cell-side-title">
                新预测 · {headLabel(condition)}
              </div>
              <div className="clock-cell-pred">
                <b className="mono">{curEval.pred}</b>
                <span>{formatClockPct(curEval.prob)}</span>
                <span className={`clock-cell-ok${curEval.correct ? " ok" : " bad"}`}>
                  {curEval.correct ? "答对" : "答错"}
                </span>
              </div>
              <div className="clock-cell-sub mono">
                合法概率质量 Σp[0..22] = {formatClockPct(curEval.legalMass)}
              </div>
              <div className="clock-top3">
                <span className="clock-top3-label">Top-3 概率（32 词表 softmax）</span>
                {curEval.top3.map((t) => (
                  <div key={t.token} className="clock-top3-row">
                    <span className="mono">#{t.rank}</span>
                    <b className="mono">{t.token}</b>
                    <span className="clock-top3-bar">
                      <i style={{ width: `${Math.max(1, t.prob * 100)}%` }} />
                    </span>
                    <span className="mono">{formatClockPct(t.prob)}</span>
                  </div>
                ))}
              </div>
            </article>
          </div>
          <p className="clock-matrix-note">
            预测落在 0..22 之外计错；softmax 在全部 32 个词表上计算，不做 mask。切换左侧
            「完整模型 / 关某头」时，弹窗内的新预测会实时重算。
          </p>
        </div>
      </div>
    </div>
  );
}

export function ClockResearch({ clock }: ClockResearchProps) {
  const logEvent = useReportLog();
  const meta = clock.meta;
  const early = clock.early.engine;
  const late = clock.late.engine;

  const [a, setA] = useState(21);
  const [b, setB] = useState(5);
  const [condition, setCondition] = useState<Condition>("full");

  const earlyEval = useMemo(() => evalClock(early, a, b), [early, a, b]);
  const lateEval = useMemo(() => evalClock(late, a, b), [late, a, b]);
  const earlySwap = useMemo(() => evalClock(early, b, a), [early, a, b]);
  const lateSwap = useMemo(() => evalClock(late, b, a), [late, a, b]);

  // Baseline full step30000 matrix (529 ordered cells) computed live once.
  const [baseMatrix, setBaseMatrix] = useState<ClockMatrixResult | null>(null);
  const [currentMatrix, setCurrentMatrix] = useState<ClockMatrixResult | null>(null);
  const [matrixStatus, setMatrixStatus] = useState<"idle" | "running" | "done">("idle");
  const [lastComputeMs, setLastComputeMs] = useState<number | null>(null);
  const [selected, setSelected] = useState<{ a: number; b: number } | null>(null);

  useEffect(() => {
    const base = computeClockMatrix(late, null);
    setBaseMatrix(base);
    setCurrentMatrix(base);
    setMatrixStatus("done");
    setLastComputeMs(base.elapsedMs);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!baseMatrix) return;
    let cancelled = false;
    setMatrixStatus("running");
    const timer = window.setTimeout(() => {
      if (cancelled) return;
      if (condition === "full") {
        setCurrentMatrix(baseMatrix);
        setLastComputeMs(baseMatrix.elapsedMs);
        setMatrixStatus("done");
        return;
      }
      const mat = computeClockMatrix(late, condition);
      if (cancelled) return;
      setCurrentMatrix(mat);
      setLastComputeMs(mat.elapsedMs);
      setMatrixStatus("done");
      logEvent({
        specimen: "clock",
        view: "自由研究",
        action: `切换矩阵条件：${headLabel(condition)}`,
        sample: "step30000 · 529 有序格",
        params: { zeroHead: conditionHead(condition) },
        result: {
          elapsedMs: Number(mat.elapsedMs.toFixed(1)),
          orderedCorrect: mat.orderedCorrect,
          groupAccuracy: Number((mat.groupAccuracy * 100).toFixed(2)),
        },
        status: "完成",
      });
    }, 30);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [condition, baseMatrix]);

  const matrixCells = useMemo<ClockMatrixCellView[]>(() => {
    if (!baseMatrix || !currentMatrix) return [];
    const out: ClockMatrixCellView[] = [];
    for (let aa = 0; aa < CLOCK_MOD; aa++) {
      for (let bb = 0; bb < CLOCK_MOD; bb++) {
        const idx = aa * CLOCK_MOD + bb;
        const base = baseMatrix.cells[idx];
        const cur = currentMatrix.cells[idx];
        let tone = "unchanged";
        let label = "其余不变";
        if (base.correct && !cur.correct) {
          tone = "broken";
          label = "原本正确 → 答错";
        } else if (!base.correct && cur.correct) {
          tone = "fixed";
          label = "原本错误 → 答对";
        }
        out.push({
          a: aa,
          b: bb,
          tone,
          title: `${aa} + ${bb} ≡ ${(aa + bb) % 23} · 原预测 ${base.pred}（${base.correct ? "对" : "错"}）→ 新预测 ${cur.pred}（${cur.correct ? "对" : "错"}）· ${label}`,
        });
      }
    }
    return out;
  }, [baseMatrix, currentMatrix]);

  // Live error counts for tri-color legend.
  const counts = useMemo(() => {
    if (!baseMatrix || !currentMatrix) return { broken: 0, fixed: 0, unchanged: 0 };
    let broken = 0;
    let fixed = 0;
    let unchanged = 0;
    for (let i = 0; i < baseMatrix.cells.length; i++) {
      const bc = baseMatrix.cells[i].correct;
      const cc = currentMatrix.cells[i].correct;
      if (bc && !cc) broken++;
      else if (!bc && cc) fixed++;
      else unchanged++;
    }
    return { broken, fixed, unchanged };
  }, [baseMatrix, currentMatrix]);

  const swap = () => {
    const na = b;
    const nb = a;
    setA(na);
    setB(nb);
    logEvent({
      specimen: "clock",
      view: "自由研究",
      action: "一键互换 (a, b) ↔ (b, a)",
      params: { before: [a, b], after: [na, nb] },
      result: {
        earlyBefore: earlyEval.pred,
        earlyAfter: earlySwap.pred,
        lateBefore: lateEval.pred,
        lateAfter: lateSwap.pred,
      },
    });
  };

  const onDialChange = (na: number, nb: number) => {
    setA(na);
    setB(nb);
  };

  // Live overlap computation for 4-head error sets (lazy).
  const [overlapState, setOverlapState] = useState<{
    status: "idle" | "running" | "done";
    elapsedMs: number;
    heads: string[];
    jaccard: Array<Array<number | null>>;
    uniqueErrors: number[];
  }>({ status: "idle", elapsedMs: 0, heads: ["L0H0", "L0H1", "L0H2", "L0H3"], jaccard: [], uniqueErrors: [] });

  const computeOverlap = () => {
    setOverlapState({ status: "running", elapsedMs: 0, heads: ["L0H0", "L0H1", "L0H2", "L0H3"], jaccard: [], uniqueErrors: [] });
    const t0 = performance.now();
    const heads = ["L0H0", "L0H1", "L0H2", "L0H3"];
    const mats = heads.map((h) => computeClockMatrix(late, h));
    const errSets = mats.map((m) => {
      const s = new Set<number>();
      m.cells.forEach((c, idx) => {
        if (!c.correct) s.add(idx);
      });
      return s;
    });
    const jaccard: Array<Array<number | null>> = heads.map((_, i) =>
      heads.map((__, j) => {
        if (i === j) return 1;
        const A = errSets[i];
        const B = errSets[j];
        let inter = 0;
        for (const v of A) if (B.has(v)) inter++;
        const union = A.size + B.size - inter;
        return union > 0 ? inter / union : 1;
      }),
    );
    const uniqueErrors = errSets.map((A, i) => {
      let count = 0;
      for (const v of A) {
        let inOther = false;
        for (let j = 0; j < errSets.length; j++) {
          if (j !== i && errSets[j].has(v)) {
            inOther = true;
            break;
          }
        }
        if (!inOther) count++;
      }
      return count;
    });
    const elapsedMs = performance.now() - t0;
    setOverlapState({ status: "done", elapsedMs, heads, jaccard, uniqueErrors });
    logEvent({
      specimen: "clock",
      view: "自由研究",
      action: "实时计算 4 头错题重合度",
      sample: "step30000 · 529 有序格",
      result: {
        elapsedMs: Number(elapsedMs.toFixed(1)),
        uniqueErrors: Object.fromEntries(heads.map((h, i) => [h, uniqueErrors[i]])),
      },
      status: "完成",
    });
  };

  const orderedCur = currentMatrix ? currentMatrix.orderedAccuracy : 0;
  const groupCur = currentMatrix ? currentMatrix.groupAccuracy : 0;
  const orderedBase = baseMatrix ? baseMatrix.orderedAccuracy : 0;

  return (
    <main className="clock-wrap">
      <header className="clock-hero">
        <div>
          <div className="ch-kicker mono">SPECIMEN II · 时钟脑 · 自由研究</div>
          <h1 className="clock-title">时钟拨盘 + 23×23 实时矩阵 + 4 头单关开关</h1>
          <p className="clock-lead">
            自由拨动 (a, b) 对比 step 5000 与 step 30000；一键互换检验交换律；在 step 30000 矩阵上方切换
            「完整模型 / 关某一头」并实时重算 529 格。钟盘仅代表模加法题意，不代表模型内部几何圆环。
          </p>
        </div>
      </header>

      <div className="clock-research-top">
        <section className="panel clock-dial-panel" aria-label="自由研究时钟表盘">
          <div className="clock-panel-head">
            <span className="panel-kicker">自由拨盘 · 选择任意 (a, b)</span>
            <span className="clock-dial-note">点击或沿圆环拨动数字；所有读数实时前向计算。</span>
          </div>
          <ClockDial a={a} b={b} onChange={onDialChange} />
          <div className="clock-swap-row">
            <button type="button" className="clock-secondary-btn" onClick={swap}>
              ⇄ 一键互换 (a, b) ↔ (b, a)：检验交换律
            </button>
            <span className="clock-swap-result mono">
              step5000：f({a},{b})={earlyEval.pred} · f({b},{a})={earlySwap.pred} ·{" "}
              {earlyEval.pred === earlySwap.pred ? "一致 ✓" : "不一致 ✗"} ｜ step30000：f({a},{b})=
              {lateEval.pred} · f({b},{a})={lateSwap.pred} ·{" "}
              {lateEval.pred === lateSwap.pred ? "一致 ✓" : "不一致 ✗"}
            </span>
          </div>
        </section>

        <section className="clock-compare-panel" aria-label="step5000 与 step30000 对比">
          {[
            { key: "early", title: "step 5000", sub: "早 / 记忆版快照", ev: earlyEval },
            { key: "late", title: "step 30000", sub: "晚 / 泛化版快照", ev: lateEval },
          ].map(({ key, title, sub, ev }) => (
            <article key={key} className={`panel clock-version-card ${key}`}>
              <div className="clock-version-head">
                <div>
                  <b>{title}</b>
                  <small>{sub}</small>
                </div>
                <span className={`clock-verdict-pill${ev.correct ? " ok" : " bad"}`}>
                  {ev.correct ? "答对" : "答错"}
                </span>
              </div>
              <div className="clock-version-expr mono">
                {a} + {b} ≡ {ev.target}（mod 23）
              </div>
              <div className="clock-version-pred">
                <span className="mono">预测 {ev.pred}</span>
                <b className="mono">{formatClockPct(ev.prob)}</b>
                <span className="mono clock-legal-mass">
                  合法质量 Σp[0..22] = {formatClockPct(ev.legalMass)}
                </span>
              </div>
              <div className="clock-version-top3">
                {ev.top3.map((t) => (
                  <span key={t.token} className={`clock-top3-chip${t.token === ev.pred ? " top" : ""}`}>
                    <b className="mono">{t.token}</b> {formatClockPct(t.prob)}
                  </span>
                ))}
              </div>
            </article>
          ))}
        </section>
      </div>

      <section className="panel clock-matrix-panel" aria-label="step30000 23×23 实时矩阵">
        <div className="clock-matrix-head">
          <div>
            <div className="panel-kicker">
              step 30000 · 23×23 实时矩阵 · 5 选 1 条件开关
            </div>
            <div className="clock-matrix-ms mono">
              {matrixStatus === "running"
                ? `正在实时重算 529 格（${headLabel(condition)}）…`
                : currentMatrix
                  ? `${headLabel(condition)} · 浏览器实测耗时 ${(lastComputeMs ?? currentMatrix.elapsedMs).toFixed(1)} ms（529 次前向）`
                  : "等待计算"}
            </div>
          </div>
          <div className="clock-condition-switch" role="group" aria-label="矩阵条件选择">
            {CONDITIONS.map((c) => (
              <button
                key={c.id}
                type="button"
                className={`clock-cond-btn${condition === c.id ? " on" : ""}`}
                aria-pressed={condition === c.id}
                onClick={() => {
                  setCondition(c.id);
                  setSelected(null);
                  logEvent({
                    specimen: "clock",
                    view: "自由研究",
                    action: `矩阵条件切换 → ${c.label}`,
                    params: { condition: c.id },
                    status: "实时重算",
                  });
                }}
              >
                {c.label}
              </button>
            ))}
          </div>
        </div>

        <div className="clock-tri-legend">
          <span><i className="clock-dot broken" /> 原本正确 → 答错 <b className="mono">{counts.broken}</b></span>
          <span><i className="clock-dot fixed" /> 原本错误 → 答对 <b className="mono">{counts.fixed}</b></span>
          <span><i className="clock-dot unchanged" /> 其余不变 <b className="mono">{counts.unchanged}</b></span>
          <span className="clock-tri-hint">点击任意格子查看 (a, b) 原预测 vs 新预测及 Top-3 概率</span>
        </div>

        {currentMatrix ? (
          <div className="clock-matrix-layout">
            <div className="clock-matrix-main">
              <ClockMatrix
                cells={matrixCells}
                onCellClick={(aa, bb) => {
                  setSelected({ a: aa, b: bb });
                  logEvent({
                    specimen: "clock",
                    view: "自由研究",
                    action: "点击矩阵格子查看详情",
                    sample: `(${aa}, ${bb})`,
                    params: { condition, a: aa, b: bb },
                  });
                }}
                selected={selected}
                ariaLabel={`step30000 条件矩阵：${headLabel(condition)}，529 有序格`}
              />
            </div>
            <aside className="clock-matrix-side">
              <div className="clock-metric-block">
                <div className="clock-section-label">口径严格区分</div>
                <div className="clock-metric-row">
                  <span>529 个有序格准确率</span>
                  <b className="mono">
                    {currentMatrix.orderedCorrect} / {currentMatrix.orderedTotal}（
                    {formatClockPct(orderedCur)}）
                  </b>
                </div>
                <div className="clock-metric-row">
                  <span>276 个无序组等权准确率</span>
                  <b className="mono">
                    {formatClockPct(groupCur)}（按 276 组平均，对角只计一次）
                  </b>
                </div>
                <div className="clock-metric-row">
                  <span>完整模型基线（有序格）</span>
                  <b className="mono">
                    {baseMatrix ? `${baseMatrix.orderedCorrect} / 529（${formatClockPct(orderedBase)}）` : "—"}
                  </b>
                </div>
                <div className="clock-metric-row">
                  <span>平均合法概率质量 Σp[0..22]</span>
                  <b className="mono">{formatClockPct(currentMatrix.legalMassMean)}</b>
                </div>
              </div>
              <p className="clock-matrix-note">
                529 个有序格与 276 个无序组（对角只计一次）是两套不同分母；矩阵按 529
                有序格逐格显示，不以色彩替代数字。全 32 词表无 mask softmax，预测落在 0..22
                之外计错。
              </p>
            </aside>
          </div>
        ) : (
          <div className="clock-matrix-loading">正在实时计算 529 格 step30000 矩阵…</div>
        )}

        <div className="clock-overlap-block">
          <div className="clock-overlap-head">
            <div>
              <div className="panel-kicker">4 头单关错误模式（按需实时计算）</div>
              <div className="clock-matrix-note">
                比较关闭 L0H0 / L0H1 / L0H2 / L0H3 后的错题集合：重合度低只说明各头「错误模式不同」，
                不宣称「某头负责某频率」。以下按 529 有序格统计错误集 Jaccard。
              </div>
            </div>
            <button
              type="button"
              className="clock-secondary-btn"
              onClick={computeOverlap}
              disabled={overlapState.status === "running"}
            >
              {overlapState.status === "running"
                ? "正在实时计算 4 头错误集…"
                : overlapState.status === "done"
                  ? "↺ 重新实时计算"
                  : "实时计算 4 头错题重合度"}
            </button>
          </div>
          {overlapState.status === "done" && (
            <div className="clock-overlap-result">
              <div className="clock-overlap-meta mono">
                浏览器实测耗时 {overlapState.elapsedMs.toFixed(1)} ms · 4 × 529 次前向 · 独特错题数：
                {overlapState.heads.map((h, i) => `${h} ${overlapState.uniqueErrors[i]}`).join(" · ")}
              </div>
              <div className="clock-table-scroll">
                <table className="clock-overlap-table">
                  <thead>
                    <tr>
                      <th>Jaccard（有序格）</th>
                      {overlapState.heads.map((h) => (
                        <th key={h} className="mono">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {overlapState.heads.map((h, i) => (
                      <tr key={h}>
                        <td className="mono">{h}</td>
                        {overlapState.heads.map((h2, j) => (
                          <td key={h2} className="mono">
                            {overlapState.jaccard[i]?.[j] != null
                              ? overlapState.jaccard[i][j]!.toFixed(3)
                              : "—"}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>

        <p className="clock-matrix-note">
          科学边界：钟盘只是 (a + b) mod 23 题意的可视化，不代表模型内部几何圆环；不同头零消融后的错题重合度低，
          只说明它们造成的错误模式不同，不能据此断言某个头负责某个频率。当前冻结快照与分口径记录见「科研验真」。
        </p>
      </section>

      {selected && (
        <CellPopup
          clock={clock}
          condition={condition}
          a={selected.a}
          b={selected.b}
          onClose={() => setSelected(null)}
        />
      )}
    </main>
  );
}
