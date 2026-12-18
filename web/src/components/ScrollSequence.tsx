import { useEffect, useRef } from "react";

import type { TokenAppearance } from "../lib/tokens";
import { formatToken } from "../lib/tokens";
import { TokenFace } from "./TokenFace";

interface ScrollSequenceProps {
  tokens: readonly number[];
  predPos: number;
  appearance: TokenAppearance;
  ariaLabel?: string;
  /** Optional highlight positions (e.g. changed token). */
  highlightPos?: number | null;
}

/**
 * Horizontally scrollable token strip for long sequences (mobile friendly).
 * Renders positions 0..predPos + the [?] target slot and auto-scrolls the
 * current prediction point into view whenever predPos changes.
 */
export function ScrollSequence({
  tokens,
  predPos,
  appearance,
  ariaLabel = "可横向滑动的输入序列",
  highlightPos = null,
}: ScrollSequenceProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const targetRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const scroller = scrollRef.current;
    const target = targetRef.current;
    if (!scroller || !target) return;
    // Keep the current prediction point pinned near the right edge.
    const left = target.offsetLeft - scroller.clientWidth + target.offsetWidth + 12;
    scroller.scrollTo({ left: Math.max(0, left), behavior: "smooth" });
  }, [predPos, tokens]);

  const prefix = tokens.slice(0, predPos + 1);

  return (
    <div
      ref={scrollRef}
      className="hscroll-strip"
      role="list"
      aria-label={ariaLabel}
      tabIndex={0}
    >
      {prefix.map((tok, pos) => (
        <div
          key={pos}
          role="listitem"
          className={`hscroll-cell${highlightPos === pos ? " is-changed" : ""}${
            pos === predPos ? " is-current" : ""
          }`}
          title={`第 ${pos + 1} 位 ${formatToken(tok, appearance)}`}
        >
          <span className="hscroll-pos mono">{pos + 1}</span>
          <TokenFace token={tok} appearance={appearance} size="xs" />
        </div>
      ))}
      <div
        ref={targetRef}
        role="listitem"
        className="hscroll-cell is-target"
        aria-label="当前待预测位置"
      >
        <span className="hscroll-pos mono">{predPos + 2}</span>
        <span className="hscroll-q">?</span>
        <span className="hscroll-target-cap">预测</span>
      </div>
    </div>
  );
}
