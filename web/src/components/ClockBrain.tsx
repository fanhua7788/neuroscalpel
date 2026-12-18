import { useCallback, useState } from "react";

import type { LoadedClockAssets } from "../engine/clockAssets";
import { ClockChallenge } from "./ClockChallenge";
import { ClockResearch } from "./ClockResearch";
import { IconBolt, IconDial, IconSliders } from "./Icons";

interface ClockBrainProps {
  clock: LoadedClockAssets;
}

type ClockView = "challenge" | "research";

export function ClockBrain({ clock }: ClockBrainProps) {
  const [view, setView] = useState<ClockView>("challenge");
  const [visited, setVisited] = useState<{ challenge: boolean; research: boolean }>({
    challenge: true,
    research: false,
  });
  const switchView = useCallback((next: ClockView) => {
    setView(next);
    setVisited((prev) => (prev[next] ? prev : { ...prev, [next]: true }));
  }, []);

  return (
    <div className="museum-shell">
      <nav className="museum-subnav" aria-label="标本 II 子视图">
        <div className="museum-subnav-title">
          <span className="museum-subnav-icon" aria-hidden="true">
            <IconDial />
          </span>
          <span>
            <b>标本 II · 时钟脑</b>
            <small>我想考考它</small>
          </span>
        </div>
        <div className="museum-tabs" role="tablist" aria-label="时钟脑子视图">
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
          <ClockChallenge clock={clock} onEnterResearch={() => switchView("research")} />
        </div>
      )}
      {visited.research && (
        <div className="tab-pane" hidden={view !== "research"}>
          <ClockResearch clock={clock} />
        </div>
      )}
    </div>
  );
}
