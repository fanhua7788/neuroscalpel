import type { ReactNode } from "react";
import { useLayoutEffect, useRef, useState } from "react";

import type { ForwardResult, HeadRef } from "../engine";
import { attentionWeights, formatPct } from "../lib/analysis";
import type { RepeatPattern } from "../lib/scene";
import type { TokenAppearance } from "../lib/tokens";
import { formatToken, formatTokenList } from "../lib/tokens";
import { TokenFace } from "./TokenFace";

export type ArcSemantic = "normal" | "cut" | "patch";

const ARC_COLORS: Record<ArcSemantic, string> = {
  normal: "#2DD4BF",
  cut: "#F43F5E",
  patch: "#F59E0B",
};

const ARC_HEIGHT = 84;
const ARC_BASE_Y = 80;

interface RowGeometry {
  width: number;
  centers: number[];
}

interface TokenRowProps {
  tokens: number[];
  predPos: number;
  appearance: TokenAppearance;
  repeat: RepeatPattern | null;
  showBrackets: boolean;
  changedPos: number | null;
  changedFlag: string;
  dimBackground: boolean;
  attention: ForwardResult | null;
  headRef: HeadRef | null;
  arcSemantic: ArcSemantic;
  arcAriaLabel: string;
  footer?: ReactNode;
}

function TokenRow({
  tokens,
  predPos,
  appearance,
  repeat,
  showBrackets,
  changedPos,
  changedFlag,
  dimBackground,
  attention,
  headRef,
  arcSemantic,
  arcAriaLabel,
  footer,
}: TokenRowProps) {
  const chipsRef = useRef<HTMLDivElement | null>(null);
  const [geom, setGeom] = useState<RowGeometry>({ width: 0, centers: [] });

  const prefix = tokens.slice(0, predPos + 1);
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
  }, [rowKey, appearance]);

  const firstSet = new Set(repeat?.firstPositions ?? []);
  const secondSet = new Set(repeat?.secondPositions ?? []);

  const hasArcs =
    Boolean(attention && headRef && geom.width > 0 && geom.centers.length >= prefix.length + 1) &&
    prefix.length > 0;

  let arcSvg: ReactNode = null;
  if (hasArcs && attention && headRef) {
    const weights = attentionWeights(attention, headRef.layer, headRef.head, predPos, predPos);
    const qx = geom.centers[predPos] ?? geom.width / 2;
    const sorted = [...weights].sort((a, b) => a.weight - b.weight || b.pos - a.pos);
    const color = ARC_COLORS[arcSemantic];
    arcSvg = (
      <svg
        className="arc-svg"
        width="100%"
        height={ARC_HEIGHT}
        viewBox={`0 0 ${geom.width} ${ARC_HEIGHT}`}
        role="img"
        aria-label={arcAriaLabel}
      >
        <line
          x1={qx}
          y1="4"
          x2={qx}
          y2={ARC_BASE_Y}
          className="arc-origin"
          stroke={color}
        />
        {sorted.map(({ pos, weight }) => {
          const x = geom.centers[pos] ?? qx;
          const dx = Math.abs(qx - x);
          const peak = Math.min(
            66,
            Math.max(11, 15 + dx * 0.17 + Math.sqrt(Math.max(weight, 0)) * 20),
          );
          const ctrlY = ARC_BASE_Y - peak / 0.75;
          const d =
            pos === predPos
              ? `M ${qx - 7} ${ARC_BASE_Y} C ${qx - 7} ${ARC_BASE_Y - 26}, ${qx + 7} ${ARC_BASE_Y - 26}, ${qx + 7} ${ARC_BASE_Y}`
              : `M ${x} ${ARC_BASE_Y} C ${x} ${ctrlY}, ${qx} ${ctrlY}, ${qx} ${ARC_BASE_Y}`;
          const sw = 0.7 + Math.sqrt(Math.max(weight, 0)) * 4.6;
          const op = Math.min(0.95, 0.14 + weight * 0.95);
          return (
            <path
              key={pos}
              d={d}
              fill="none"
              stroke={color}
              strokeWidth={sw}
              strokeOpacity={op}
              strokeLinecap="round"
              strokeDasharray={arcSemantic === "cut" ? "3 3" : undefined}
              className="arc-path"
            >
              <title>{`第 ${pos + 1} 位 ${formatToken(prefix[pos], appearance)} · ${formatPct(weight)}`}</title>
            </path>
          );
        })}
        <circle cx={qx} cy={ARC_BASE_Y} r="2.4" fill={color} />
      </svg>
    );
  }

  const bracketRow =
    showBrackets && repeat && repeat.firstPositions.length > 0 && repeat.secondPositions.length > 0 ? (
      <div className="bracket-row" aria-hidden="true">
        <div
          className="repeat-bracket first"
          style={{
            gridColumn: `${repeat.firstPositions[0] + 1} / span ${repeat.firstPositions.length}`,
          }}
        >
          前文出现过
        </div>
        <div
          className="repeat-bracket second"
          style={{
            gridColumn: `${repeat.secondPositions[0] + 1} / span ${repeat.secondPositions.length}`,
          }}
        >
          刚才再次出现
        </div>
      </div>
    ) : null;

  return (
    <div className="token-row">
      {arcSvg && (
        <div className="arc-zone" style={{ height: ARC_HEIGHT }}>
          {arcSvg}
        </div>
      )}
      {bracketRow}
      <div className="chips-row" ref={chipsRef} role="list" aria-label="已给出的图案序列">
        {prefix.map((tok, pos) => {
          const isFirst = firstSet.has(pos);
          const isSecond = secondSet.has(pos);
          const isChanged = changedPos === pos;
          const isDim = dimBackground && !isFirst && !isSecond && !isChanged;
          const cls = [
            "token-chip",
            appearance === "pattern" ? "pattern-chip" : "number-chip",
            isFirst ? "seg-first" : "",
            isSecond ? "seg-second" : "",
            isChanged ? "changed" : "",
            isDim ? "dim" : "",
          ]
            .filter(Boolean)
            .join(" ");
          return (
            <div key={pos} role="listitem" className={cls}>
              {appearance === "pattern" && <span className="chip-pos">{pos + 1}</span>}
              {isChanged && <span className="chip-flag">{changedFlag}</span>}
              <span className="chip-face">
                <TokenFace token={tok} appearance={appearance} size="md" />
              </span>
            </div>
          );
        })}
        <div
          role="listitem"
          className="token-chip target-slot"
          aria-label="接下来是什么"
        >
          {appearance === "pattern" && <span className="chip-pos">{predPos + 2}</span>}
          <span className="chip-q">?</span>
          <span className="chip-target-label">下一个</span>
        </div>
      </div>
      {footer}
    </div>
  );
}

export interface TokenStripProps {
  cleanTokens: number[];
  corruptedTokens?: number[] | null;
  predPos: number;
  appearance: TokenAppearance;
  repeat: RepeatPattern | null;
  changedPos?: number | null;
  showRepeatBrackets?: boolean;
  dimBackground?: boolean;
  attentionPrimary?: ForwardResult | null;
  headRef?: HeadRef | null;
  arcSemantic?: ArcSemantic;
  arcAriaLabel?: string;
  headerLeft?: ReactNode;
  headerRight?: ReactNode;
  footer?: ReactNode;
}

export function TokenStrip({
  cleanTokens,
  corruptedTokens,
  predPos,
  appearance,
  repeat,
  changedPos = null,
  showRepeatBrackets = true,
  dimBackground = true,
  attentionPrimary = null,
  headRef = null,
  arcSemantic = "normal",
  arcAriaLabel = "注意力弧线",
  headerLeft,
  headerRight,
  footer,
}: TokenStripProps) {
  const isDual = Boolean(corruptedTokens);

  const patternSummary =
    repeat && !isDual ? (
      <div className="pattern-summary">
        <span className="ps-label">重复规律</span>
        <span className="ps-body">
          <b className="seg-first-text">[{formatTokenList(repeat.first, appearance)}]</b>
          <span className="ps-ellipsis"> ... </span>
          <b className="seg-second-text">[{formatTokenList(repeat.second, appearance)}]</b> →{" "}
          <b className="ps-question">[ ? ]</b>
        </span>
      </div>
    ) : null;

  const cleanFooter = isDual ? patternSummary : (footer ?? patternSummary);

  let corruptedFooter: ReactNode = corruptedTokens ? (
    <div className="pattern-summary changed">
      <span className="ps-label">唯一改动</span>
      <span className="ps-body">
        前文里的{" "}
        <b className="ps-old">
          {formatToken(cleanTokens[changedPos ?? 0], appearance)}
        </b>{" "}
        换成了{" "}
        <b className="ps-new">
          {formatToken(corruptedTokens[changedPos ?? 0], appearance)}
        </b>
        <span className="ps-muted">（只改了这 1 个图案）</span>
      </span>
    </div>
  ) : null;

  return (
    <section className="panel strip-panel" aria-label="图案序列条">
      {(headerLeft || headerRight) && (
        <div className="strip-head">
          {headerLeft && <div className="strip-title">{headerLeft}</div>}
          {headerRight && <div className="strip-sub">{headerRight}</div>}
        </div>
      )}
      {isDual && corruptedTokens ? (
        <div className="strip-dual">
          <div className="strip-col">
            <div className="col-label">
              <span className="col-name">原来的输入</span>
              <span className="col-sub">前 {predPos + 1} 个图案 + [ ? ]</span>
            </div>
            <TokenRow
              tokens={cleanTokens}
              predPos={predPos}
              appearance={appearance}
              repeat={repeat}
              showBrackets={showRepeatBrackets}
              changedPos={changedPos}
              changedFlag="原"
              dimBackground={dimBackground}
              attention={attentionPrimary}
              headRef={headRef}
              arcSemantic={arcSemantic}
              arcAriaLabel={arcAriaLabel}
              footer={cleanFooter}
            />
          </div>
          <div className="strip-col">
            <div className="col-label">
              <span className="col-name amber">换了线索的输入</span>
              <span className="col-sub amber">
                只改 1 个图案：{formatToken(cleanTokens[changedPos ?? 0], appearance)} →{" "}
                {formatToken(corruptedTokens[changedPos ?? 0], appearance)}
              </span>
            </div>
            <TokenRow
              tokens={corruptedTokens}
              predPos={predPos}
              appearance={appearance}
              repeat={null}
              showBrackets={false}
              changedPos={changedPos}
              changedFlag="新"
              dimBackground={dimBackground}
              attention={null}
              headRef={null}
              arcSemantic={arcSemantic}
              arcAriaLabel={arcAriaLabel}
              footer={corruptedFooter}
            />
          </div>
        </div>
      ) : (
        <TokenRow
          tokens={cleanTokens}
          predPos={predPos}
          appearance={appearance}
          repeat={repeat}
          showBrackets={showRepeatBrackets}
          changedPos={changedPos}
          changedFlag="改"
          dimBackground={dimBackground}
          attention={attentionPrimary}
          headRef={headRef}
          arcSemantic={arcSemantic}
          arcAriaLabel={arcAriaLabel}
          footer={cleanFooter}
        />
      )}
    </section>
  );
}
