import type { ReactNode } from "react";
import { useLayoutEffect, useMemo, useRef, useState } from "react";

import type { ForwardResult, HeadRef } from "../engine";
import { attentionWeights, formatPct } from "../lib/analysis";
import type { TokenAppearance } from "../lib/tokens";
import { formatToken } from "../lib/tokens";
import { TokenFace } from "./TokenFace";

export type ArcTone = "cyan" | "amber" | "red" | "violet";

const TONE_COLOR: Record<ArcTone, string> = {
  cyan: "#2ee6d6",
  amber: "#f5a623",
  red: "#ff4767",
  violet: "#a78bfa",
};

const ARC_H = 48;
const ARC_BASE_Y = 45;

interface RowGeometry {
  width: number;
  centers: number[];
}

export interface ProbeStripProps {
  tokens: readonly number[];
  predPos: number;
  appearance: TokenAppearance;
  /** Live forward result whose attention row at predPos drives the arcs. */
  attention?: ForwardResult | null;
  headRef?: HeadRef | null;
  headLabel?: string | null;
  /** Visual amplitude multiplier for arcs (e.g. |head scale| in the sandbox). */
  arcBoost?: number;
  arcTone?: ArcTone;
  arcDashed?: boolean;
  /** Optional note appended to arc titles (e.g. gain-weighted visualization disclaimer). */
  arcWeightNote?: string;
  firstPositions?: readonly number[];
  secondPositions?: readonly number[];
  editable?: boolean;
  onTokenClick?: (pos: number) => void;
  activeEditPos?: number | null;
  targetLabel?: string;
  compactTarget?: boolean;
  arcPlaceholder?: ReactNode;
  ariaLabel?: string;
  footer?: ReactNode;
}

/**
 * Compact instrument-style token strip used by the Challenge and Sandbox tabs.
 * Renders the visible causal prefix (positions 0..predPos) + [ ? ] slot and
 * draws real attention arcs measured from DOM chip centres.
 */
export function ProbeStrip({
  tokens,
  predPos,
  appearance,
  attention = null,
  headRef = null,
  headLabel = null,
  arcBoost = 1,
  arcTone = "cyan",
  arcDashed = false,
  arcWeightNote,
  firstPositions,
  secondPositions,
  editable = false,
  onTokenClick,
  activeEditPos = null,
  targetLabel = "下一个",
  compactTarget = false,
  arcPlaceholder,
  ariaLabel = "输入序列与待预测位置",
  footer,
}: ProbeStripProps) {
  const prefix = useMemo(() => tokens.slice(0, predPos + 1), [tokens, predPos]);
  const nCells = prefix.length + 1;
  const chipsRef = useRef<HTMLDivElement | null>(null);
  const [geom, setGeom] = useState<RowGeometry>({ width: 0, centers: [] });

  const rowKey = `${prefix.join(",")}|${appearance}|${predPos}`;

  useLayoutEffect(() => {
    const el = chipsRef.current;
    if (!el) return;
    const measure = () => {
      const width = el.clientWidth;
      const centers: number[] = [];
      const kids = el.children;
      for (let i = 0; i < kids.length; i++) {
        const kid = kids[i] as HTMLElement;
        centers.push(kid.offsetLeft + kid.offsetWidth / 2);
      }
      setGeom((prev) => {
        if (
          prev.width === width &&
          prev.centers.length === centers.length &&
          prev.centers.every((v, i) => Math.abs(v - centers[i]) < 0.25)
        ) {
          return prev;
        }
        return { width, centers };
      });
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [rowKey]);

  const firstSet = useMemo(() => new Set(firstPositions ?? []), [firstPositions]);
  const secondSet = useMemo(() => new Set(secondPositions ?? []), [secondPositions]);

  let arcSvg: ReactNode = null;
  if (
    attention &&
    headRef &&
    geom.width > 0 &&
    geom.centers.length >= prefix.length + 1 &&
    prefix.length > 0
  ) {
    const weights = attentionWeights(attention, headRef.layer, headRef.head, predPos, predPos);
    const qx = geom.centers[predPos] ?? geom.width / 2;
    const sorted = [...weights].sort((a, b) => a.weight - b.weight || b.pos - a.pos);
    const color = TONE_COLOR[arcTone];
    const boostAbs = Math.abs(arcBoost);
    arcSvg = (
      <svg
        className="pstrip-arc-svg"
        width="100%"
        height={ARC_H}
        viewBox={`0 0 ${geom.width} ${ARC_H}`}
        role="img"
        aria-label={
          headLabel
            ? `${headLabel} 在预测位置的注意力光弧（${ariaLabel}）`
            : `注意力光弧（${ariaLabel}）`
        }
      >
        <line
          x1={qx}
          y1="4"
          x2={qx}
          y2={ARC_BASE_Y}
          stroke={color}
          className="pstrip-arc-origin"
        />
        {sorted.map(({ pos, weight }) => {
          const x = geom.centers[pos] ?? qx;
          const dx = Math.abs(qx - x);
          const effective = Math.max(0, weight * boostAbs);
          const peak = Math.min(
            36,
            Math.max(7, 8 + dx * 0.16 + Math.sqrt(effective) * 18),
          );
          const ctrlY = ARC_BASE_Y - peak / 0.75;
          const d =
            pos === predPos
              ? `M ${qx - 6} ${ARC_BASE_Y} C ${qx - 6} ${ARC_BASE_Y - 20}, ${
                  qx + 6
                } ${ARC_BASE_Y - 20}, ${qx + 6} ${ARC_BASE_Y}`
              : `M ${x} ${ARC_BASE_Y} C ${x} ${ctrlY}, ${qx} ${ctrlY}, ${qx} ${ARC_BASE_Y}`;
          const sw = 0.6 + Math.sqrt(effective) * 4.4;
          const op = Math.min(0.95, 0.05 + effective * 0.95);
          return (
            <path
              key={pos}
              d={d}
              fill="none"
              stroke={color}
              strokeWidth={sw}
              strokeOpacity={op}
              strokeLinecap="round"
              strokeDasharray={arcDashed ? "3 3" : undefined}
              className="pstrip-arc-path"
            >
              <title>
                {`${headLabel ? `${headLabel} · ` : ""}第 ${pos + 1} 位 ${formatToken(
                  prefix[pos],
                  appearance,
                )} · 注意力权重 ${formatPct(weight)}${
                  arcWeightNote ? ` · ${arcWeightNote}` : ""
                }`}
              </title>
            </path>
          );
        })}
        <circle cx={qx} cy={ARC_BASE_Y} r="2.3" fill={color} opacity={boostAbs < 1e-6 ? 0.35 : 0.95} />
      </svg>
    );
  }

  return (
    <div className="pstrip">
      <div className="pstrip-arc-zone" style={{ height: ARC_H }}>
        {arcSvg ?? <div className="pstrip-arc-empty">{arcPlaceholder ?? null}</div>}
      </div>
      <div
        className="pstrip-chips"
        ref={chipsRef}
        style={{ gridTemplateColumns: `repeat(${nCells}, minmax(0, 1fr))` }}
        role="list"
        aria-label={ariaLabel}
      >
        {prefix.map((tok, pos) => {
          const isFirst = firstSet.has(pos);
          const isSecond = secondSet.has(pos);
          const isActiveEdit = activeEditPos === pos;
          const cls = [
            "pstrip-chip",
            appearance === "number" ? "is-num" : "is-pattern",
            isFirst ? "seg-first" : "",
            isSecond ? "seg-second" : "",
            isActiveEdit ? "is-editing" : "",
            editable ? "editable" : "",
          ]
            .filter(Boolean)
            .join(" ");
          const inner = (
            <>
              {appearance === "pattern" && <span className="pstrip-pos">{pos + 1}</span>}
              <span className="pstrip-face">
                <TokenFace token={tok} appearance={appearance} size="xs" />
              </span>
            </>
          );
          if (editable && onTokenClick) {
            return (
              <button
                key={pos}
                type="button"
                role="listitem"
                className={cls}
                onClick={() => onTokenClick(pos)}
                title={`第 ${pos + 1} 位：点击替换词元`}
                aria-label={`第 ${pos + 1} 位 ${formatToken(tok, appearance)}，点击替换`}
              >
                {inner}
              </button>
            );
          }
          return (
            <div
              key={pos}
              role="listitem"
              className={cls}
              title={`第 ${pos + 1} 位 ${formatToken(tok, appearance)}`}
            >
              {inner}
            </div>
          );
        })}
        <div
          role="listitem"
          className={`pstrip-chip pstrip-target${compactTarget ? " compact" : ""}`}
          aria-label="待预测位置"
        >
          {appearance === "pattern" && <span className="pstrip-pos">{predPos + 2}</span>}
          <span className="pstrip-q">?</span>
          {!compactTarget && <span className="pstrip-target-label">{targetLabel}</span>}
        </div>
      </div>
      {footer}
    </div>
  );
}
