import { useEffect, useId, useRef, useState } from "react";
import type { PointerEvent } from "react";

import { CLOCK_MOD, clockTarget } from "../lib/clock";

export interface ClockDialPrediction {
  key: string;
  /** Text nameplate, e.g. 甲 / 乙. */
  label: string;
  /** Raw argmax token 0..31; values 23..31 are illegal clock digits. */
  value: number;
}

interface ClockDialProps {
  a: number;
  b: number;
  onChange: (a: number, b: number) => void;
  showResult?: boolean;
  disabled?: boolean;
  ariaLabel?: string;
  /** Optional live predictions from the two anonymous snapshots. */
  predictions?: readonly ClockDialPrediction[];
  /** Truth value; defaults to (a + b) % 23. */
  truthValue?: number;
}

const VIEW = 520;
const CX = VIEW / 2;
const CY = VIEW / 2;
const R_NUM = 174;
const CELL_R = 18.5;
const R_DIAL = 202;
const R_TRUTH = 230;
const R_HUB = 42;
const R_TIP = 138;
const PLATE_RADIUS = 94;
const PLATE_OFFSET = 44;
const PLATE_W = 76;
const PLATE_H = 28;

function angleFor(value: number): number {
  // 0 at top, increasing clockwise.
  return (value / CLOCK_MOD) * Math.PI * 2 - Math.PI / 2;
}

function cellPoint(value: number, radius: number): { x: number; y: number } {
  return polar(angleFor(value), radius);
}

function polar(angle: number, radius: number): { x: number; y: number } {
  return { x: CX + Math.cos(angle) * radius, y: CY + Math.sin(angle) * radius };
}

function arcBetweenAngles(a0: number, a1: number, radius: number): string {
  const p0 = polar(a0, radius);
  const p1 = polar(a1, radius);
  const largeArc = a1 - a0 > Math.PI ? 1 : 0;
  return `M ${p0.x.toFixed(2)} ${p0.y.toFixed(2)} A ${radius} ${radius} 0 ${largeArc} 1 ${p1.x.toFixed(2)} ${p1.y.toFixed(2)}`;
}

function arcPathSteps(startVal: number, steps: number, radius: number): string {
  if (steps <= 0) return "";
  const a0 = angleFor(startVal);
  const a1 = angleFor((startVal + steps) % CLOCK_MOD);
  return arcBetweenAngles(a0, a1, radius);
}

function isLegalPrediction(value: number): boolean {
  return Number.isFinite(value) && value >= 0 && value < CLOCK_MOD;
}

export function ClockDial({
  a,
  b,
  onChange,
  showResult = true,
  disabled = false,
  ariaLabel = "23 格模加法时钟表盘",
  predictions,
  truthValue,
}: ClockDialProps) {
  const [active, setActive] = useState<"a" | "b">("a");
  const [demoKey, setDemoKey] = useState(0);
  const gradId = useId().replace(/:/g, "");
  const svgRef = useRef<SVGSVGElement | null>(null);
  const activeRef = useRef<"a" | "b">("a");
  activeRef.current = active;
  const draggingRef = useRef(false);
  const lastPickedRef = useRef<number | null>(null);

  const truth = truthValue ?? clockTarget(a, b);
  const truthAngle = angleFor(truth);
  const preds = predictions ?? [];
  const hasPredictions = preds.length > 0;
  const legalPreds = preds.filter((p) => isLegalPrediction(p.value));
  const illegalPreds = preds.filter((p) => !isLegalPrediction(p.value));
  const sameTick =
    preds.length === 2 &&
    legalPreds.length === 2 &&
    legalPreds[0].value === legalPreds[1].value;
  const sameTickValue = sameTick ? legalPreds[0].value : null;

  const setOperand = (which: "a" | "b", value: number) => {
    const v = ((value % CLOCK_MOD) + CLOCK_MOD) % CLOCK_MOD;
    if (which === "a") onChange(v, b);
    else onChange(a, v);
  };

  const pickFromPointer = (clientX: number, clientY: number) => {
    const svg = svgRef.current;
    if (!svg || disabled) return;
    const rect = svg.getBoundingClientRect();
    const x = ((clientX - rect.left) / rect.width) * VIEW;
    const y = ((clientY - rect.top) / rect.height) * VIEW;
    const dx = x - CX;
    const dy = y - CY;
    if (Math.hypot(dx, dy) < 52) return;
    let ang = Math.atan2(dy, dx) + Math.PI / 2;
    if (ang < 0) ang += Math.PI * 2;
    const val = Math.round((ang / (Math.PI * 2)) * CLOCK_MOD) % CLOCK_MOD;
    if (lastPickedRef.current === val) return;
    lastPickedRef.current = val;
    setOperand(activeRef.current, val);
  };

  const onPointerDown = (e: PointerEvent<SVGSVGElement>) => {
    if (disabled) return;
    draggingRef.current = true;
    lastPickedRef.current = null;
    e.currentTarget.setPointerCapture?.(e.pointerId);
    pickFromPointer(e.clientX, e.clientY);
  };
  const onPointerMove = (e: PointerEvent<SVGSVGElement>) => {
    if (!draggingRef.current || disabled) return;
    pickFromPointer(e.clientX, e.clientY);
  };
  const endDrag = () => {
    draggingRef.current = false;
    lastPickedRef.current = null;
  };

  useEffect(() => {
    // Keeps demoKey referenced so the explicit demo action re-renders cleanly.
  }, [demoKey]);

  // Truth outer-ring marker.
  const truthArc = arcBetweenAngles(truthAngle - 0.42 * ((Math.PI * 2) / CLOCK_MOD), truthAngle + 0.42 * ((Math.PI * 2) / CLOCK_MOD), R_TRUTH);
  const truthRadial = { x: Math.cos(truthAngle), y: Math.sin(truthAngle) };
  const truthPerpUnit = { x: -Math.sin(truthAngle), y: Math.cos(truthAngle) };
  const caretTip = {
    x: CX + truthRadial.x * 207,
    y: CY + truthRadial.y * 207,
  };
  const caretBase = {
    x: CX + truthRadial.x * 223,
    y: CY + truthRadial.y * 223,
  };
  const caretL = {
    x: caretBase.x + truthPerpUnit.x * 7,
    y: caretBase.y + truthPerpUnit.y * 7,
  };
  const caretR = {
    x: caretBase.x - truthPerpUnit.x * 7,
    y: caretBase.y - truthPerpUnit.y * 7,
  };

  // Draw beta underneath alpha so overlapping same-tick needles stay readable.
  const pointerData = [...legalPreds].sort(
    (x, y) => (x.key === "beta" ? 0 : 1) - (y.key === "beta" ? 0 : 1),
  );

  const predAria = hasPredictions
    ? `；${preds
        .map(
          (p) =>
            `${p.label}预测${isLegalPrediction(p.value) ? ` ${p.value}` : `盘外非法词元 #${p.value}`}`,
        )
        .join("，")}`
    : "";

  return (
    <div className={`clock-dial${disabled ? " is-disabled" : ""}`}>
      <div className="clock-dial-top">
        <div className="clock-operand-tabs" role="group" aria-label="选择要拨动的操作数">
          <button
            type="button"
            className={`clock-op-tab a${active === "a" ? " on" : ""}`}
            aria-pressed={active === "a"}
            onClick={() => setActive("a")}
            disabled={disabled}
          >
            <span className="clock-op-tag">A</span>
            <b className="mono">{a}</b>
            <small>第一个加数</small>
          </button>
          <button
            type="button"
            className={`clock-op-tab b${active === "b" ? " on" : ""}`}
            aria-pressed={active === "b"}
            onClick={() => setActive("b")}
            disabled={disabled}
          >
            <span className="clock-op-tag">B</span>
            <b className="mono">{b}</b>
            <small>第二个加数</small>
          </button>
        </div>
        <button
          type="button"
          className="clock-demo-btn"
          disabled={disabled}
          onClick={() => {
            setActive("a");
            onChange(21, 5);
            setDemoKey((k) => k + 1);
          }}
        >
          示范：21 + 5 → 3
        </button>
      </div>

      {illegalPreds.length > 0 && (
        <div className="clock-dial-illegal-row" role="status" aria-live="polite">
          {illegalPreds.map((p) => (
            <span key={p.key} className={`clock-illegal-badge ${p.key}`}>
              {p.label}：盘外非法词元 (#{p.value})
            </span>
          ))}
        </div>
      )}

      <div className="clock-dial-stage">
        <svg
          ref={svgRef}
          className="clock-dial-svg"
          viewBox={`0 0 ${VIEW} ${VIEW}`}
          role="group"
          aria-label={`${ariaLabel}，当前 ${a} + ${b} ≡ ${truth}（mod 23），外圈真值刻度 ${truth}${predAria}，当前调节 ${
            active === "a" ? "A" : "B"
          }`}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
        >
          <defs>
            <radialGradient id={gradId} cx="50%" cy="50%" r="50%">
              <stop offset="0%" stopColor="rgba(46,230,214,0.18)" />
              <stop offset="100%" stopColor="rgba(4,8,14,0)" />
            </radialGradient>
          </defs>

          <circle cx={CX} cy={CY} r={R_DIAL - 64} fill={`url(#${gradId})`} />
          <circle cx={CX} cy={CY} r={R_DIAL} className="clock-ring-outer" />
          <circle cx={CX} cy={CY} r={R_DIAL - 58} className="clock-ring-inner" />
          <circle cx={CX} cy={CY} r={R_TRUTH} className="clock-truth-ring" />

          {/* Outer truth calibration ticks */}
          {Array.from({ length: CLOCK_MOD }, (_, v) => {
            const p1 = cellPoint(v, R_TRUTH - 5);
            const p2 = cellPoint(v, R_TRUTH + 5);
            const isTruth = v === truth;
            return (
              <line
                key={`truth-tick-${v}`}
                x1={p1.x}
                y1={p1.y}
                x2={p2.x}
                y2={p2.y}
                className={isTruth ? "clock-truth-tick is-truth" : "clock-truth-tick"}
              />
            );
          })}

          {/* Truth arc + inward caret: independent outer-ring standard marker */}
          <path d={truthArc} className="clock-truth-arc" />
          <polygon
            points={`${caretTip.x.toFixed(2)},${caretTip.y.toFixed(2)} ${caretL.x.toFixed(2)},${caretL.y.toFixed(2)} ${caretR.x.toFixed(2)},${caretR.y.toFixed(2)}`}
            className="clock-truth-caret"
          />

          {/* Baseline inner ticks */}
          {Array.from({ length: CLOCK_MOD }, (_, v) => {
            const p1 = cellPoint(v, R_DIAL - 10);
            const p2 = cellPoint(v, R_DIAL);
            return (
              <line
                key={`tick-${v}`}
                x1={p1.x}
                y1={p1.y}
                x2={p2.x}
                y2={p2.y}
                className="clock-tick"
              />
            );
          })}

          {/* Fallback operand arcs when no predictions are supplied (e.g. free research) */}
          {!hasPredictions && a > 0 && (
            <path
              key={`arc-a-${a}-${demoKey}`}
              d={arcPathSteps(0, a, R_DIAL - 46)}
              className="clock-arc clock-arc-a"
            />
          )}
          {!hasPredictions && b > 0 && (
            <path
              key={`arc-b-${a}-${b}-${demoKey}`}
              d={arcPathSteps(a, b, R_DIAL - 72)}
              className="clock-arc clock-arc-b"
            />
          )}

          {/* Number ring 0..22 */}
          {Array.from({ length: CLOCK_MOD }, (_, v) => {
            const p = cellPoint(v, R_NUM);
            const isA = v === a;
            const isB = v === b;
            const isFallbackResult = !hasPredictions && showResult && v === truth;
            const isAlphaPred = hasPredictions && legalPreds.some((x) => x.key === "alpha" && x.value === v);
            const isBetaPred = hasPredictions && legalPreds.some((x) => x.key === "beta" && x.value === v);
            const cls = [
              "clock-cell",
              isA ? "is-a" : "",
              isB ? "is-b" : "",
              isFallbackResult ? "is-result" : "",
              isAlphaPred ? "is-pred-alpha" : "",
              isBetaPred ? "is-pred-beta" : "",
            ]
              .filter(Boolean)
              .join(" ");
            return (
              <g
                key={v}
                className={cls}
                transform={`translate(${p.x.toFixed(2)} ${p.y.toFixed(2)})`}
                role="button"
                tabIndex={disabled ? -1 : 0}
                aria-label={`数字 ${v}${isA ? "（当前 A）" : ""}${isB ? "（当前 B）" : ""}${
                  isAlphaPred ? "（甲预测）" : ""
                }${isBetaPred ? "（乙预测）" : ""}${isFallbackResult ? "（真值）" : ""}`}
                onClick={(e) => {
                  e.stopPropagation();
                  if (!disabled) setOperand(active, v);
                }}
                onKeyDown={(e) => {
                  if (!disabled && (e.key === "Enter" || e.key === " ")) {
                    e.preventDefault();
                    setOperand(active, v);
                  }
                }}
              >
                <circle r={CELL_R} className="clock-cell-bg" />
                <text textAnchor="middle" dominantBaseline="central" className="clock-cell-num">
                  {v}
                </text>
              </g>
            );
          })}

          {/* Prominent double ring when both snapshots predict the same tick */}
          {sameTickValue != null &&
            (() => {
              const p = cellPoint(sameTickValue, R_NUM);
              return (
                <g className="clock-double-ring" aria-hidden="true">
                  <circle cx={p.x} cy={p.y} r={CELL_R + 7} className="clock-double-ring-outer" />
                  <circle cx={p.x} cy={p.y} r={CELL_R + 12.5} className="clock-double-ring-inner" />
                </g>
              );
            })()}

          {/* Two physical glowing prediction pointers + nameplates */}
          {hasPredictions &&
            pointerData.map((p) => {
              const isAlpha = p.key === "alpha";
              const ang = angleFor(p.value);
              const deg = (p.value / CLOCK_MOD) * 360;
              const rp = { x: Math.cos(ang), y: Math.sin(ang) };
              const pp = { x: -Math.sin(ang), y: Math.cos(ang) };
              const offset = isAlpha ? PLATE_OFFSET : -PLATE_OFFSET;
              const px = CX + rp.x * PLATE_RADIUS + pp.x * offset;
              const py = CY + rp.y * PLATE_RADIUS + pp.y * offset;
              const shaftX = CX + rp.x * PLATE_RADIUS;
              const shaftY = CY + rp.y * PLATE_RADIUS;
              const cls = `clock-pointer-group ${isAlpha ? "alpha" : "beta"}`;
              return (
                <g key={p.key} className={cls}>
                  <g transform={`rotate(${deg} ${CX} ${CY})`}>
                    <line
                      x1={CX}
                      y1={CY - R_HUB}
                      x2={CX}
                      y2={CY - R_TIP}
                      className="clock-pointer-shaft"
                    />
                    {isAlpha ? (
                      <polygon
                        points={`${CX},${CY - R_TIP - 12} ${CX - 9},${CY - R_TIP + 3} ${CX + 9},${CY - R_TIP + 3}`}
                        className="clock-pointer-head"
                      />
                    ) : (
                      <polygon
                        points={`${CX},${CY - R_TIP - 13} ${CX - 8},${CY - R_TIP} ${CX},${CY - R_TIP + 11} ${CX + 8},${CY - R_TIP}`}
                        className="clock-pointer-head"
                      />
                    )}
                    <circle cx={CX} cy={CY - R_HUB} r="4.5" className="clock-pointer-tail" />
                  </g>
                  <line
                    x1={shaftX.toFixed(2)}
                    y1={shaftY.toFixed(2)}
                    x2={px.toFixed(2)}
                    y2={py.toFixed(2)}
                    className="clock-plate-leader"
                  />
                  <g transform={`translate(${px.toFixed(2)} ${py.toFixed(2)})`} className="clock-pointer-plate">
                    <rect
                      x={-PLATE_W / 2}
                      y={-PLATE_H / 2}
                      width={PLATE_W}
                      height={PLATE_H}
                      rx="8"
                      className="clock-pointer-plate-bg"
                    />
                    <text x="0" y="1" textAnchor="middle" dominantBaseline="central" className="clock-pointer-plate-text">
                      {p.label} · {p.value}
                    </text>
                  </g>
                </g>
              );
            })}

          {/* Center hub */}
          <circle cx={CX} cy={CY} r={R_HUB - 4} className="clock-hub-bg" />
          <text x={CX} y={CY - 7} textAnchor="middle" className="clock-center-op">
            {a} + {b}
          </text>
          <text x={CX} y={CY + 15} textAnchor="middle" className="clock-center-res">
            mod 23
          </text>
        </svg>
      </div>

      <div className="clock-dial-legend">
        {hasPredictions &&
          legalPreds.map((p) => {
            const tone = p.key === "alpha" ? "alpha" : "beta";
            return (
              <span key={p.key} className={`clock-legend-chip ${tone}`}>
                <i className={`clock-legend-needle ${tone}`} /> {p.label} 指针
              </span>
            );
          })}
        {hasPredictions && (
          <span className="clock-legend-chip same">
            <i className="clock-legend-ring" /> 同刻度双环
          </span>
        )}
        <span className="clock-legend-chip truth">
          <i className="clock-legend-truth" /> 外圈真值刻度：{truth}
        </span>
      </div>

      <p className="clock-dial-footnote">
        表盘仅表达 0–22 模加法题意（非模型内部几何）；预测概率均为全 32 词表 softmax。
      </p>

      <div className="clock-dial-steppers">
        <div className="clock-stepper-group">
          <span className="clock-stepper-label">A</span>
          <button
            type="button"
            onClick={() => setOperand("a", a - 1)}
            disabled={disabled}
            aria-label="A 减 1"
          >
            −
          </button>
          <b className="mono">{a}</b>
          <button
            type="button"
            onClick={() => setOperand("a", a + 1)}
            disabled={disabled}
            aria-label="A 加 1"
          >
            +
          </button>
        </div>
        <div className="clock-stepper-group">
          <span className="clock-stepper-label">B</span>
          <button
            type="button"
            onClick={() => setOperand("b", b - 1)}
            disabled={disabled}
            aria-label="B 减 1"
          >
            −
          </button>
          <b className="mono">{b}</b>
          <button
            type="button"
            onClick={() => setOperand("b", b + 1)}
            disabled={disabled}
            aria-label="B 加 1"
          >
            +
          </button>
        </div>
        <span className="clock-stepper-hint">点击或沿圆环拖动拨 A / B；也可用上方加减按钮</span>
      </div>
    </div>
  );
}
