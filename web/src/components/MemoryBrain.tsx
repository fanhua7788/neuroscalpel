import { useCallback, useRef, useState } from "react";

import type { ForwardOptions, ForwardResult, ModelMetaLike, NeuroScalpelEngine } from "../engine";
import type { CasesFile } from "../lib/scene";
import type { EvalProbesFile } from "../lib/probes";
import type { TokenAppearance } from "../lib/tokens";
import { Challenge } from "./Challenge";
import { IconBolt, IconCircuit, IconSliders } from "./Icons";
import { Sandbox } from "./Sandbox";
import type { ResearchInjection } from "./Sandbox";

interface MemoryBrainProps {
  engine: NeuroScalpelEngine;
  casesFile: CasesFile;
  probes: EvalProbesFile;
  meta: ModelMetaLike;
  appearance: TokenAppearance;
  runForward: (tokens: readonly number[], options?: ForwardOptions) => ForwardResult;
  recordForwardMs?: (ms: number) => void;
}

type MemoryView = "challenge" | "research";

export function MemoryBrain({
  engine,
  casesFile,
  probes,
  meta,
  appearance,
  runForward,
  recordForwardMs,
}: MemoryBrainProps) {
  const [view, setView] = useState<MemoryView>("challenge");
  const [visited, setVisited] = useState<{ challenge: boolean; research: boolean }>({
    challenge: true,
    research: false,
  });
  const [injected, setInjected] = useState<ResearchInjection | null>(null);
  const nonceRef = useRef(0);

  const switchView = useCallback((next: MemoryView) => {
    setView(next);
    setVisited((prev) => (prev[next] ? prev : { ...prev, [next]: true }));
  }, []);

  const handleSendToResearch = useCallback(
    (tokens: number[], predPos: number, label: string) => {
      nonceRef.current += 1;
      setInjected({ tokens, predPos, label, nonce: nonceRef.current });
      switchView("research");
    },
    [switchView],
  );

  return (
    <div className="museum-shell">
      <nav className="museum-subnav" aria-label="标本 I 子视图">
        <div className="museum-subnav-title">
          <span className="museum-subnav-icon" aria-hidden="true">
            <IconCircuit />
          </span>
          <span>
            <b>标本 I · 记忆脑</b>
            <small>我想拆开它</small>
          </span>
        </div>
        <div className="museum-tabs" role="tablist" aria-label="记忆脑子视图">
          <button
            type="button"
            role="tab"
            aria-selected={view === "challenge"}
            className={`museum-tab${view === "challenge" ? " on" : ""}`}
            onClick={() => switchView("challenge")}
          >
            <IconBolt className="museum-tab-ico" aria-hidden="true" /> 挑战
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={view === "research"}
            className={`museum-tab${view === "research" ? " on" : ""}`}
            onClick={() => switchView("research")}
          >
            <IconSliders className="museum-tab-ico" aria-hidden="true" /> 自由研究
          </button>
        </div>
      </nav>

      {visited.challenge && (
        <div className="tab-pane" hidden={view !== "challenge"}>
          <Challenge
            engine={engine}
            casesFile={casesFile}
            probes={probes}
            meta={meta}
            appearance={appearance}
            runForward={runForward}
            onSendToResearch={handleSendToResearch}
          />
        </div>
      )}
      {visited.research && (
        <div className="tab-pane" hidden={view !== "research"}>
          <Sandbox
            engine={engine}
            casesFile={casesFile}
            probes={probes}
            meta={meta}
            appearance={appearance}
            recordForwardMs={recordForwardMs}
            injected={injected}
          />
        </div>
      )}
    </div>
  );
}
