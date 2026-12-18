import type { KeyboardEvent } from "react";

import type { HeadVisualState } from "../lib/scene";
import { HEADS } from "../lib/scene";

interface CircuitDiagramProps {
  headStates: Record<string, HeadVisualState>;
  activeHeadId: string | null;
  ablatedIds: string[];
  onHoverHead: (id: string | null) => void;
  onToggleHead: (id: string) => void;
  onRestore: () => void;
}

const CENTERS = [118, 314, 510, 706];
const NODE_W = 168;
const NODE_H = 42;
const L0_TOP = 28;
const L1_TOP = 112;
const BUS_TOP_Y = 88;
const BUS_BOTTOM_Y = 174;

const STATE_TEXT: Record<HeadVisualState, string> = {
  normal: "正常",
  cut: "已关闭",
  pulse: "兜底脉冲",
  patch: "已移入",
};

const STATE_ARIA: Record<HeadVisualState, string> = {
  normal: "正常（启用）",
  cut: "已关闭（零消融）",
  pulse: "兜底脉冲",
  patch: "已移入信号",
};

function wireStroke(state: HeadVisualState): string {
  if (state === "cut") return "#F43F5E";
  if (state === "patch") return "#F59E0B";
  if (state === "pulse") return "#2DD4BF";
  return "#2B3E55";
}

export function CircuitDiagram({
  headStates,
  activeHeadId,
  ablatedIds,
  onHoverHead,
  onToggleHead,
  onRestore,
}: CircuitDiagramProps) {
  const handleKey = (event: KeyboardEvent<SVGGElement>, id: string) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      onToggleHead(id);
    }
  };

  const renderNode = (
    id: string,
    layer: number,
    head: number,
    role: string,
    centerX: number,
    topY: number,
  ) => {
    const state = headStates[id] ?? "normal";
    const left = centerX - NODE_W / 2;
    const bottomY = topY + NODE_H;
    const cx = centerX;
    const isActive = activeHeadId === id;

    return (
      <g
        key={id}
        className={`circuit-node state-${state}${isActive ? " active" : ""}`}
        role="button"
        tabIndex={0}
        aria-label={`${id} ${role}，${STATE_ARIA[state]}；点击切换开关，悬停查看注意力弧线`}
        onClick={() => onToggleHead(id)}
        onKeyDown={(event) => handleKey(event, id)}
        onMouseEnter={() => onHoverHead(id)}
        onMouseLeave={() => onHoverHead(null)}
        onFocus={() => onHoverHead(id)}
        onBlur={() => onHoverHead(null)}
      >
        {state === "pulse" && (
          <rect
            className="pulse-ring"
            x={left - 4}
            y={topY - 4}
            width={NODE_W + 8}
            height={NODE_H + 8}
            rx="8"
          />
        )}
        {isActive && (
          <rect
            className="node-hover-ring"
            x={left - 5.5}
            y={topY - 5.5}
            width={NODE_W + 11}
            height={NODE_H + 11}
            rx="8"
          />
        )}
        <rect className="node-box" x={left} y={topY} width={NODE_W} height={NODE_H} rx="5" />
        <text className="node-id" x={left + 12} y={topY + 16}>
          {id}
        </text>
        <text className="node-role" x={left + NODE_W - 10} y={topY + 16} textAnchor="end">
          {role}
        </text>
        <text className="node-state" x={left + 12} y={topY + 33}>
          {STATE_TEXT[state]}
        </text>
        <circle className="node-led" cx={left + NODE_W - 13} cy={topY + 28} r="2.6" />

        {state === "cut" ? (
          <g className="wire-cut" stroke={wireStroke(state)}>
            <line x1={cx} y1={bottomY} x2={cx} y2={bottomY + 5} />
            <line
              x1={cx}
              y1={bottomY + 15}
              x2={cx}
              y2={layer === 0 ? BUS_TOP_Y : BUS_BOTTOM_Y}
            />
            <path
              d={`M ${cx - 4.5} ${bottomY + 7} L ${cx + 4.5} ${bottomY + 13} M ${cx - 4.5} ${
                bottomY + 13
              } L ${cx + 4.5} ${bottomY + 7}`}
            />
          </g>
        ) : (
          <line
            className={
              state === "patch" ? "wire wire-patch" : state === "pulse" ? "wire wire-pulse" : "wire"
            }
            x1={cx}
            y1={bottomY}
            x2={cx}
            y2={layer === 0 ? BUS_TOP_Y : BUS_BOTTOM_Y}
            stroke={wireStroke(state)}
          />
        )}
      </g>
    );
  };

  return (
    <section className="panel circuit-panel" aria-label="2×4 头电路图">
      <div className="circuit-head">
        <div className="circuit-title-wrap">
          <span className="panel-kicker">2×4 电路 · 点击任意头自由开关</span>
          <span className="circuit-legend" aria-hidden="true">
            <i className="lg-dot ok" />
            正常
            <i className="lg-dot cut" />
            已关闭
          </span>
        </div>
        <div className="circuit-actions">
          <span className="circuit-hint">
            悬停看注意力弧线 · 点击开关（零消融 z_h 于 W_O 前，保留 b_O）
          </span>
          <button
            type="button"
            className="btn-mini"
            onClick={onRestore}
            disabled={ablatedIds.length === 0}
          >
            ↺ 复原全部头
          </button>
        </div>
      </div>

      <svg
        className="circuit-svg"
        viewBox="0 0 820 196"
        width="100%"
        role="group"
        aria-label="两层四头电路图，悬停查看注意力，点击切换关闭状态"
      >
        <g className="circuit-ruler" aria-hidden="true">
          <line x1="4" y1="18" x2="4" y2="182" />
          {Array.from({ length: 17 }, (_, i) => (
            <line key={i} x1="0" y1={20 + i * 10} x2="4" y2={20 + i * 10} />
          ))}
        </g>

        <text className="layer-label" x="10" y="47">
          L0
        </text>
        <text className="layer-sub" x="10" y="59">
          前驱
        </text>
        <text className="layer-label" x="10" y="131">
          L1
        </text>
        <text className="layer-sub" x="10" y="143">
          归纳
        </text>

        <line className="bus-line" x1="96" y1={BUS_TOP_Y} x2="764" y2={BUS_TOP_Y} />
        <text className="bus-label" x="412" y="103" textAnchor="middle">
          残差流 + FFN
        </text>
        {CENTERS.map((cx) => (
          <line
            key={`top-stub-${cx}`}
            className="wire"
            x1={cx}
            y1={BUS_TOP_Y}
            x2={cx}
            y2={L1_TOP}
            stroke="#2B3E55"
          />
        ))}

        <line className="bus-line" x1="96" y1={BUS_BOTTOM_Y} x2="764" y2={BUS_BOTTOM_Y} />
        <path className="bus-arrow" d="M 760 170 L 768 174 L 760 178" fill="none" />
        <text className="bus-label" x="412" y="190" textAnchor="middle">
          → lm_head · logits @ pred_pos=10
        </text>

        {HEADS.map((h) => {
          const centerX = CENTERS[h.head];
          const topY = h.layer === 0 ? L0_TOP : L1_TOP;
          return renderNode(h.id, h.layer, h.head, h.role, centerX, topY);
        })}
      </svg>
    </section>
  );
}
