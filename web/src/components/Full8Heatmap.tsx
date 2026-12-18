import type { Full8Progress, Full8Result, HeadStat } from "../lib/scanTypes";

interface Full8HeatmapProps {
  heads: HeadStat[] | null;
  result: Full8Result | null;
  ctrlTotal: number;
  indTotal?: number;
  progress?: Full8Progress | null;
  status?: "idle" | "running" | "done" | "cancelled" | "error";
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * Progressive 8-head dissection heatmap. Updates live as the worker streams
 * cumulative stats per probe. When a scan is cancelled mid-way, untested
 * tracks/items show "—" and denominators reflect the probes actually measured.
 */
export function Full8Heatmap({
  heads,
  result,
  ctrlTotal,
  indTotal,
  progress = null,
  status = "idle",
}: Full8HeatmapProps) {
  if (!heads || heads.length === 0) {
    return (
      <div className="hm-empty">
        {status === "cancelled"
          ? "已取消：尚无已测探针数据（未测项显示 —）。"
          : status === "error"
            ? "本次扫描未能启动：已停止加载动画，请检查网络后点击「↻ 联网重试」重新初始化 Worker。"
            : "点击「全 8 单头完整解剖」后，热力图会随 900 次前向逐格升温。"}
      </div>
    );
  }
  const finalHeads = result?.heads ?? heads;
  const indDone = result ? (indTotal ?? 50) : (progress?.indDone ?? 0);
  const ctrlDone = result ? ctrlTotal : (progress?.ctrlDone ?? 0);
  const indBaseCorrect = result?.indBaseCorrect ?? progress?.indBaseCorrect ?? 0;
  const ctrlBaseCorrect = result?.ctrlBaseCorrect ?? progress?.ctrlBaseCorrect ?? 0;
  const running = status === "running";

  return (
    <div className="hm" aria-label="全 8 单头完整解剖热力图">
      <div className="hm-head-row">
        <span className="hm-head-cell head" />
        <span className="hm-head-cell">
          {indDone > 0
            ? `复制题：原答对中翻错（已测 ${indDone}/${indTotal ?? 50}）`
            : "复制题：原答对中翻错（尚未测到）"}
        </span>
        <span className="hm-head-cell">
          {ctrlDone > 0
            ? `顺序题：保住 / 误伤（已测 ${ctrlDone}/${ctrlTotal}）`
            : "顺序题：保住 / 误伤（尚未测到）"}
        </span>
      </div>
      {finalHeads.map((h) => {
        const indMeasured = indDone > 0;
        const ctrlMeasured = ctrlDone > 0;
        const baseOk = indBaseCorrect;
        const flipRatio = indMeasured && baseOk > 0 ? clamp01(h.indFlipped / baseOk) : 0;
        const dropRatio = indMeasured ? clamp01(h.indMeanSignedDropPp / 40) : 0;
        const indIntensity = Math.max(flipRatio * 0.85, dropRatio * 0.45);
        const harmedRatio =
          ctrlMeasured && ctrlBaseCorrect > 0
            ? clamp01(1 - h.ctrlKept / Math.max(1, ctrlBaseCorrect))
            : 0;
        const changeRatio = ctrlMeasured ? clamp01(h.ctrlMeanAbsChangePp / 10) : 0;
        const ctrlIntensity = Math.max(harmedRatio * 0.75, changeRatio * 0.6);
        return (
          <div className="hm-row" key={h.head}>
            <span className="hm-head-id mono">{h.head}</span>
            <div
              className={`hm-cell ind${indMeasured ? "" : " is-empty"}`}
              style={{
                background: indMeasured
                  ? `rgba(46, 230, 214, ${0.05 + indIntensity * 0.42})`
                  : undefined,
              }}
              title={
                indMeasured
                  ? `${h.head} 零消融：已测复制题中原答对 ${baseOk} 条中翻错 ${h.indFlipped} 条，平均有符号跌幅 ${h.indMeanSignedDropPp.toFixed(2)} pp`
                  : `${h.head} 复制题尚未测到`
              }
            >
              {indMeasured ? (
                <>
                  <span className="hm-big mono">
                    {h.indFlipped}
                    <small>/{baseOk || "—"}</small>
                  </span>
                  <span className="hm-sub mono">{h.indMeanSignedDropPp.toFixed(1)} pp</span>
                </>
              ) : (
                <>
                  <span className="hm-big mono">—</span>
                  <span className="hm-sub mono">未测</span>
                </>
              )}
            </div>
            <div
              className={`hm-cell ctrl${ctrlMeasured ? "" : " is-empty"}`}
              style={{
                background: ctrlMeasured
                  ? `rgba(255, 71, 103, ${0.04 + ctrlIntensity * 0.42})`
                  : undefined,
              }}
              title={
                ctrlMeasured
                  ? `${h.head} 零消融：固定顺序对照保住 ${h.ctrlKept}/${ctrlBaseCorrect} 条，误伤 ${h.ctrlHarmed} 条（${h.ctrlFlippedPoints} 个位置改判），平均 |Δp| ${h.ctrlMeanAbsChangePp.toFixed(2)} pp`
                  : `${h.head} 固定顺序对照尚未测到`
              }
            >
              {ctrlMeasured ? (
                <>
                  <span className="hm-big mono">
                    {h.ctrlKept}
                    <small>/{ctrlBaseCorrect || "—"}</small>
                  </span>
                  <span className="hm-sub mono">
                    误伤 {h.ctrlHarmed} · 均变 {h.ctrlMeanAbsChangePp.toFixed(2)} pp
                  </span>
                </>
              ) : (
                <>
                  <span className="hm-big mono">—</span>
                  <span className="hm-sub mono">未测</span>
                </>
              )}
            </div>
          </div>
        );
      })}
      {running && progress && (
        <div className="hm-progress-note mono">
          渐进累积中：{progress.doneProbes}/{progress.totalProbes} 条探针已汇总（每个格子都在实时更新）
        </div>
      )}
      {status === "cancelled" && (
        <div className="hm-progress-note cancelled mono">
          已取消：已测 {progress?.doneProbes ?? 0}/{progress?.totalProbes ?? 100} 条探针；未测项显示 —，分母按实际已测数标注。
        </div>
      )}
      {status === "error" && (
        <div className="hm-progress-note cancelled mono">
          已中断：已测 {progress?.doneProbes ?? 0}/{progress?.totalProbes ?? 100} 条探针；加载动画已停止，请点击「↻ 联网重试」重新初始化 Worker。
        </div>
      )}
    </div>
  );
}
