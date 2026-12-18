import { useMemo, useState } from "react";

import type { ForwardResult } from "../engine";
import { formatPct, rankTokens } from "../lib/analysis";
import type { TokenAppearance } from "../lib/tokens";
import { formatToken } from "../lib/tokens";
import { TokenFace } from "./TokenFace";

type SpectrumMode = "prob" | "logit";

interface TopKSpectrumProps {
  result: ForwardResult;
  predPos: number;
  targetTok: number;
  appearance: TokenAppearance;
  vocabSize: number;
  k?: number;
  title?: string;
}

/** Compact real-time Top-K probability / logit spectrum (engine-computed). */
export function TopKSpectrum({
  result,
  predPos,
  targetTok,
  appearance,
  vocabSize,
  k = 8,
  title = "Top-8 频谱",
}: TopKSpectrumProps) {
  const [mode, setMode] = useState<SpectrumMode>("prob");

  const ranked = useMemo(
    () => rankTokens(result, predPos, vocabSize),
    [result, predPos, vocabSize],
  );
  const top = ranked.slice(0, k);
  const targetEntry = ranked.find((e) => e.token === targetTok);
  const rows =
    targetEntry && !top.some((e) => e.token === targetTok) ? [...top, targetEntry] : top;

  const maxProb = Math.max(...rows.map((e) => e.prob), 1e-12);
  const maxLogit = Math.max(...rows.map((e) => e.logit));
  const minLogit = Math.min(...rows.map((e) => e.logit));
  const logitSpan = maxLogit - minLogit || 1;

  const barPct = (entry: (typeof rows)[number]): number => {
    if (mode === "prob") return Math.max(1.5, (entry.prob / maxProb) * 100);
    return Math.max(1.5, ((entry.logit - minLogit) / logitSpan) * 100);
  };

  return (
    <div className="pspec" aria-label={`${title}（实时）`}>
      <div className="pspec-head">
        <span className="pspec-title">{title}</span>
        <div className="pspec-toggle" role="group" aria-label="频谱显示口径">
          <button
            type="button"
            className={mode === "prob" ? "on" : ""}
            aria-pressed={mode === "prob"}
            onClick={() => setMode("prob")}
          >
            概率
          </button>
          <button
            type="button"
            className={mode === "logit" ? "on" : ""}
            aria-pressed={mode === "logit"}
            onClick={() => setMode("logit")}
          >
            Logits
          </button>
        </div>
      </div>
      <div className="pspec-rows">
        {rows.map((entry) => {
          const isTarget = entry.token === targetTok;
          const value =
            mode === "prob" ? formatPct(entry.prob) : entry.logit.toFixed(2);
          return (
            <div
              key={entry.token}
              className={`pspec-row${entry.rank === 1 ? " is-top" : ""}${
                isTarget ? " is-target" : ""
              }`}
              title={`#${entry.token} ${formatToken(entry.token, appearance)} · p=${formatPct(
                entry.prob,
              )} · logit=${entry.logit.toFixed(3)}`}
            >
              <span className="pspec-rank mono">#{entry.rank}</span>
              <span className="pspec-token">
                <TokenFace token={entry.token} appearance={appearance} size="xs" />
              </span>
              <span className="pspec-track">
                <span
                  className={`pspec-bar${isTarget ? " target" : ""}${
                    entry.rank === 1 ? " top" : ""
                  }`}
                  style={{ width: `${barPct(entry)}%` }}
                />
              </span>
              <span className="pspec-val mono">{value}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
