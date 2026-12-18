import { CLOCK_MOD } from "../lib/clock";
import type { ClockSplitClass } from "../lib/clock";

export interface ClockMatrixCellView {
  a: number;
  b: number;
  tone: string;
  title: string;
  split?: ClockSplitClass | null;
  mark?: number | null;
}

interface ClockMatrixProps {
  cells: ClockMatrixCellView[];
  ariaLabel?: string;
  onCellClick?: (a: number, b: number) => void;
  selected?: { a: number; b: number } | null;
  showSplitMarks?: boolean;
}

export function ClockMatrix({
  cells,
  ariaLabel = "23×23 模加法答案矩阵（529 个有序格）",
  onCellClick,
  selected = null,
  showSplitMarks = false,
}: ClockMatrixProps) {
  return (
    <div className="clock-matrix-block">
      <div className="clock-matrix-axis-label mono">行 = a（0..22）· 列 = b（0..22）· 共 23×23 = 529 个有序格</div>
      <div className="clock-matrix-scroll">
        <div
          className="clock-matrix-grid"
          role="grid"
          aria-label={ariaLabel}
          style={{ gridTemplateColumns: `repeat(${CLOCK_MOD}, 19px)` }}
        >
          {cells.map((c) => {
            const isSel = selected && selected.a === c.a && selected.b === c.b;
            const cls = [
              "clock-mcell",
              `tone-${c.tone}`,
              showSplitMarks && c.split ? `split-${c.split}` : "",
              c.mark != null ? "is-marked" : "",
              isSel ? "is-selected" : "",
            ]
              .filter(Boolean)
              .join(" ");
            const content = (
              <>
                {c.mark != null && <span className="clock-mcell-mark">{c.mark}</span>}
              </>
            );
            if (onCellClick) {
              return (
                <button
                  key={`${c.a}-${c.b}`}
                  type="button"
                  role="gridcell"
                  className={cls}
                  data-a={c.a}
                  data-b={c.b}
                  data-mark={c.mark ?? undefined}
                  title={c.title}
                  aria-label={c.title}
                  onClick={() => onCellClick(c.a, c.b)}
                >
                  {content}
                </button>
              );
            }
            return (
              <span
                key={`${c.a}-${c.b}`}
                role="gridcell"
                className={cls}
                data-a={c.a}
                data-b={c.b}
                data-mark={c.mark ?? undefined}
                title={c.title}
                aria-label={c.title}
              >
                {content}
              </span>
            );
          })}
        </div>
      </div>
    </div>
  );
}
