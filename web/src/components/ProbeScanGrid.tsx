import type { ControlCell, InductionCell, ProbeCell } from "../lib/scanTypes";
import type { TokenAppearance } from "../lib/tokens";
import { formatToken } from "../lib/tokens";
import { formatPct } from "../lib/analysis";

interface ProbeScanGridProps {
  appearance: TokenAppearance;
  indCells: Array<InductionCell | null>;
  ctrlCells: Array<ControlCell | null>;
  running: boolean;
  cancelled?: boolean;
  counterexampleKey?: string | null;
  onSelectCell?: (cell: ProbeCell) => void;
}

function inductionState(cell: InductionCell | null, running: boolean): string {
  if (!cell) return running ? "pending loading" : "pending";
  if (!cell.baseOk) return "na";
  return cell.flipped ? "flipped" : "noeffect";
}

function controlState(cell: ControlCell | null, running: boolean): string {
  if (!cell) return running ? "pending loading" : "pending";
  if (!cell.baseAllOk) return "na";
  return cell.kept ? "kept" : "harmed";
}

export function ProbeScanGrid({
  appearance,
  indCells,
  ctrlCells,
  running,
  cancelled = false,
  counterexampleKey = null,
  onSelectCell,
}: ProbeScanGridProps) {
  const indLit = indCells.filter((c): c is InductionCell => c !== null);
  const ctrlLit = ctrlCells.filter((c): c is ControlCell => c !== null);

  const indBaseCorrect = indLit.filter((c) => c.baseOk).length;
  const indFlipped = indLit.filter((c) => c.flipped).length;
  const indNoEffect = indLit.filter((c) => c.baseOk && c.afterOk).length;
  const indBaseWrong = indLit.filter((c) => !c.baseOk).length;

  const ctrlBaseCorrect = ctrlLit.filter((c) => c.baseAllOk).length;
  const ctrlKept = ctrlLit.filter((c) => c.kept).length;
  const ctrlHarmed = ctrlLit.filter((c) => c.baseAllOk && !c.kept).length;

  const renderIndCell = (cell: InductionCell | null, i: number) => {
    const state = inductionState(cell, running);
    const key = `induction:${i}`;
    if (!cell) {
      return (
        <span key={i} className={`scan-lamp ${state}`} aria-hidden="true" />
      );
    }
    const label = cell.baseOk
      ? cell.flipped
        ? `复制探针 #${i + 1}（test_idx ${cell.testIdx}）：原答对，关掉方案后已翻错（目标概率 ${formatPct(
            cell.baseProb,
          )} → ${formatPct(cell.afterProb)}）`
        : `复制探针 #${i + 1}（test_idx ${cell.testIdx}）：原答对，关掉方案后仍答对（目标概率 ${formatPct(
            cell.baseProb,
          )} → ${formatPct(cell.afterProb)}）`
      : `复制探针 #${i + 1}（test_idx ${cell.testIdx}）：基线原本未答对（不计入分母）`;
    const title = `${label} · AI 新选 ${formatToken(cell.afterTop1, appearance)}`;
    const canClick = Boolean(onSelectCell);
    if (!canClick) {
      return <span key={i} className={`scan-lamp ${state}`} title={title} aria-label={label} />;
    }
    return (
      <button
        key={i}
        type="button"
        className={`scan-lamp ${state}${counterexampleKey === key ? " is-counterexample" : ""}`}
        title={title}
        aria-label={label}
        onClick={() => onSelectCell?.(cell)}
      />
    );
  };

  const renderCtrlCell = (cell: ControlCell | null, i: number) => {
    const state = controlState(cell, running);
    const key = `control:${i}`;
    if (!cell) {
      return <span key={i} className={`scan-lamp ${state}`} aria-hidden="true" />;
    }
    const label = cell.kept
      ? `对照探针 #${i + 1}（${cell.controlId}）：${cell.nPositions} 个预测点全部保住`
      : `对照探针 #${i + 1}（${cell.controlId}）：误伤，${cell.flippedPositions.length} 个预测点被改判（最坏跌幅 ${cell.worstDropPp.toFixed(
          1,
        )} pp）`;
    const title = `${label} · 平均 |Δp| ${(
      Math.abs(cell.afterMeanProb - cell.baseMeanProb) * 100
    ).toFixed(2)} pp`;
    const canClick = Boolean(onSelectCell);
    if (!canClick) {
      return <span key={i} className={`scan-lamp ${state}`} title={title} aria-label={label} />;
    }
    return (
      <button
        key={i}
        type="button"
        className={`scan-lamp ${state}${counterexampleKey === key ? " is-counterexample" : ""}`}
        title={title}
        aria-label={label}
        onClick={() => onSelectCell?.(cell)}
      />
    );
  };

  return (
    <div className="scan-grid" aria-label="100 格抽样复验检测灯">
      <div className="scan-row">
        <div className="scan-row-head">
          <span className="scan-row-title">
            复制题 <small>test_ind 50 条抽样 · 每条 j=1 复制点</small>
          </span>
          <span className="scan-row-nums">
            <span className="mono">
              {running
                ? `已点亮 ${indLit.length + ctrlLit.length}/100 · `
                : cancelled
                  ? `已测 ${indLit.length + ctrlLit.length}/100（已取消）· `
                  : ""}
              翻错 <b className="ok">{indFlipped}</b> / {indBaseCorrect}（原本答对）
            </span>
            <span className="scan-row-sub">
              未起效 {indNoEffect} · 基线原本不会 {indBaseWrong}
            </span>
          </span>
        </div>
        <div className="scan-lamps">{indCells.map((c, i) => renderIndCell(c, i))}</div>
      </div>

      <div className="scan-row">
        <div className="scan-row-head">
          <span className="scan-row-title">
            固定顺序对照 <small>已知 32 环局部规则 50 条抽样（非未见验证集）</small>
          </span>
          <span className="scan-row-nums">
            <span className="mono">
              保住 <b className={ctrlHarmed > 0 ? "warn" : "ok"}>{ctrlKept}</b> /{" "}
              {ctrlBaseCorrect}（原本答对）
            </span>
            <span className="scan-row-sub">误伤 {ctrlHarmed} 条</span>
          </span>
        </div>
        <div className="scan-lamps">
          {ctrlCells.map((c, i) => renderCtrlCell(c, i))}
        </div>
      </div>

      <div className="scan-legend">
        <span>
          <i className="scan-dot flipped" /> 复制题已翻错（目标）
        </span>
        <span>
          <i className="scan-dot noeffect" /> 复制题未起效
        </span>
        <span>
          <i className="scan-dot kept" /> 对照题保住
        </span>
        <span>
          <i className="scan-dot harmed" /> 对照题误伤
        </span>
        <span>
          <i className="scan-dot na" /> 基线原本未答对（不计分母）
        </span>
        <span>
          <i className="scan-dot pending" /> 待检测
        </span>
      </div>
    </div>
  );
}
