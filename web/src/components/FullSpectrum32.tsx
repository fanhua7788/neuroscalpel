import { useMemo, useState } from "react";

import type { ForwardResult } from "../engine";
import { formatPct, rankTokens } from "../lib/analysis";
import type { TokenAppearance } from "../lib/tokens";
import { formatToken } from "../lib/tokens";
import { TokenFace } from "./TokenFace";

type SpectrumMode = "prob" | "logit";

interface FullSpectrum32Props {
  result: ForwardResult;
  predPos: number;
  targetTok: number;
  appearance: TokenAppearance;
  vocabSize: number;
}

/** All-vocab (32 channel) real-time logits / probability oscilloscope bars. */
export function FullSpectrum32({
  result,
  predPos,
  targetTok,
  appearance,
  vocabSize,
}: FullSpectrum32Props) {
  const [mode, setMode] = useState<SpectrumMode>("prob");

  const ranked = useMemo(
    () => rankTokens(result, predPos, vocabSize),
    [result, predPos, vocabSize],
  );
  const off = predPos * vocabSize;
  const probs: number[] = [];
  const logits: number[] = [];
  for (let t = 0; t < vocabSize; t++) {
    probs.push(result.probs[off + t]);
    logits.push(result.logits[off + t]);
  }
  const maxProb = Math.max(...probs, 1e-12);
  const maxLogit = Math.max(...logits);
  const minLogit = Math.min(...logits);
  const logitSpan = maxLogit - minLogit || 1;
  const top1 = ranked[0];
  const top5 = ranked.slice(0, 5);

  const heightPct = (t: number): number => {
    if (mode === "prob") return Math.max(2, (probs[t] / maxProb) * 100);
    const frac = (logits[t] - minLogit) / logitSpan;
    return Math.max(2, frac * 100);
  };

  return (
    <section className="spec32" aria-label="32 通道实时示波器频谱">
      <div className="spec32-head">
        <div className="spec32-title-wrap">
          <span className="panel-kicker">32 通道 LOGITS / 概率示波器</span>
          <span className="spec32-sub mono">
            {mode === "prob"
              ? "柱高线性归一于当前最高概率"
              : `logit 范围 ${minLogit.toFixed(2)} … ${maxLogit.toFixed(2)}`}
          </span>
        </div>
        <div className="pspec-toggle" role="group" aria-label="示波器显示口径">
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

      <div
        className="spec32-chart"
        role="img"
        aria-label={`32 通道频谱：Top-1 ${formatToken(
          top1.token,
          appearance,
        )} ${formatPct(top1.prob)}；目标 ${formatToken(targetTok, appearance)} ${formatPct(
          probs[targetTok],
        )}`}
      >
        {probs.map((p, t) => {
          const cls = [
            "spec32-col",
            t === targetTok ? "is-target" : "",
            t === top1.token ? "is-top" : "",
          ]
            .filter(Boolean)
            .join(" ");
          return (
            <div
              key={t}
              className={cls}
              title={`#${t} ${formatToken(t, appearance)} · p=${formatPct(
                p,
              )} · logit=${logits[t].toFixed(3)}`}
            >
              <span className="spec32-bar" style={{ height: `${heightPct(t)}%` }} />
              <span className="spec32-id mono">{appearance === "number" ? `#${t}` : String(t)}</span>
            </div>
          );
        })}
      </div>

      <div className="spec32-top5">
        <span className="spec32-top5-label">Top-5</span>
        {top5.map((e) => (
          <span
            key={e.token}
            className={`spec32-top5-item${e.token === targetTok ? " is-target" : ""}`}
          >
            <b className="mono">#{e.rank}</b>
            <TokenFace token={e.token} appearance={appearance} size="xs" />
            <span className="mono">{formatPct(e.prob)}</span>
          </span>
        ))}
      </div>
    </section>
  );
}
