import { useEffect, useMemo, useRef, useState } from "react";

import type { ReportPayload } from "../lib/report";
import { buildReportMarkdown, buildReportPrintHtml } from "../lib/report";

interface ExportReportModalProps {
  payload: ReportPayload;
  onClose: () => void;
}

function tsForFile(): string {
  const d = new Date();
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(d.getHours())}${pad(
    d.getMinutes(),
  )}${pad(d.getSeconds())}`;
}

function downloadFile(filename: string, content: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1500);
}

export function ExportReportModal({ payload, onClose }: ExportReportModalProps) {
  const closeRef = useRef<HTMLButtonElement | null>(null);
  const iframeRef = useRef<HTMLIFrameElement | null>(null);
  const [showPrint, setShowPrint] = useState(false);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    closeRef.current?.focus();
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const jsonText = useMemo(() => JSON.stringify(payload, null, 2), [payload]);
  const mdText = useMemo(() => buildReportMarkdown(payload), [payload]);
  const printHtml = useMemo(() => buildReportPrintHtml(payload), [payload]);
  const baseName = `neuroscalpel_report_${tsForFile()}`;

  const exportJson = () => {
    downloadFile(`${baseName}.json`, jsonText, "application/json;charset=utf-8");
    setSavedNotice(`已开始下载可复算 JSON：${baseName}.json`);
  };
  const exportMd = () => {
    downloadFile(`${baseName}.md`, mdText, "text/markdown;charset=utf-8");
    setSavedNotice(`已开始下载 Markdown：${baseName}.md`);
  };
  const copyJson = async () => {
    try {
      await navigator.clipboard.writeText(jsonText);
      setSavedNotice("已复制可复算 JSON 到剪贴板");
    } catch {
      setSavedNotice("剪贴板不可用，请直接下载 JSON 文件");
    }
  };

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="modal-panel export-panel" role="dialog" aria-modal="true" aria-labelledby="export-title">
        <div className="modal-head">
          <div>
            <div className="modal-kicker">EXPORT · 可复算实验报告</div>
            <h2 id="export-title">导出报告 · JSON / Markdown / 打印视图</h2>
          </div>
          <button
            type="button"
            ref={closeRef}
            className="modal-close"
            onClick={onClose}
            aria-label="关闭导出报告"
          >
            ×
          </button>
        </div>
        <div className="modal-body">
          {!showPrint ? (
            <>
              <div className="export-summary">
                <div className="export-summary-item">
                  <span>操作记录</span>
                  <b className="mono">{payload.events.length} 条事件</b>
                </div>
                <div className="export-summary-item">
                  <span>当前视图</span>
                  <b>{payload.activeView}</b>
                </div>
                <div className="export-summary-item">
                  <span>双标本哈希</span>
                  <b className="mono">6 条（3 个 .pt + 3 个 .bin）</b>
                </div>
                <div className="export-summary-item">
                  <span>批量扫描状态</span>
                  <b className="mono">
                    {Number((payload.scans as { count?: number }).count ?? 0)} 条扫描事件
                  </b>
                </div>
              </div>

              <div className="export-actions">
                <button type="button" className="export-btn primary" onClick={exportJson}>
                  ⬇ 导出可复算 JSON（.json · 推荐）
                </button>
                <button type="button" className="export-btn" onClick={exportMd}>
                  ⬇ 导出 Markdown（.md）
                </button>
                <button type="button" className="export-btn" onClick={() => setShowPrint(true)}>
                  🖨 打开打印视图
                </button>
                <button type="button" className="export-btn" onClick={copyJson}>
                  📋 复制 JSON
                </button>
              </div>
              {savedNotice && <div className="export-notice">{savedNotice}</div>}

              <div className="export-includes">
                <div className="panel-kicker">报告包含（均可复算）</div>
                <ul>
                  <li>双标本全部 6 条模型 / 权重 SHA-256：记忆脑 model.pt ↔ weights.bin；时钟脑 step_05000.pt ↔ early_step5000.bin、step_30000.pt ↔ late_step30000.bin</li>
                  <li>时钟脑两份冻结快照标签统一为 第 5,000 步 / 第 30,000 步，附 train / dev / locked_test 组等权与有序分口径数值</li>
                  <li>记忆脑严格区隔 50+50 抽样复验 与 500+288 项目全量基准，不混算、不合并分母</li>
                  <li>完整操作栈、参数快照、判断与押注结果、批量扫描完成状态（Worker runId / specimenId、完成或取消、实际分母）</li>
                  <li>两份《科学边界声明》与复现种子 / 引擎口径；打印视图在窄屏转为清晰块级布局，宽表自动折行不截断</li>
                </ul>
              </div>

              <div className="export-preview">
                <div className="panel-kicker">当前状态预览</div>
                <pre className="export-pre mono">{JSON.stringify(payload.currentState, null, 2)}</pre>
                <div className="panel-kicker">事件摘要（最新 8 条）</div>
                <div className="export-event-list">
                  {payload.events.length === 0 ? (
                    <div className="export-empty">尚无记录的操作；先去开场或两座标本馆试一试。</div>
                  ) : (
                    payload.events
                      .slice(-8)
                      .reverse()
                      .map((e, i) => (
                        <div key={i} className="export-event-row">
                          <span className="mono">{e.ts.slice(11, 19)}</span>
                          <span className="export-event-spec">{e.specimen}</span>
                          <span className="export-event-action">{e.action}</span>
                          <span className="export-event-status">{e.status ?? ""}</span>
                        </div>
                      ))
                  )}
                </div>
              </div>
            </>
          ) : (
            <div className="export-print-view">
              <div className="export-print-bar">
                <button type="button" className="export-btn" onClick={() => setShowPrint(false)}>
                  ← 返回导出选项
                </button>
                <button
                  type="button"
                  className="export-btn primary"
                  onClick={() => {
                    const win = iframeRef.current?.contentWindow;
                    if (win) {
                      win.focus();
                      win.print();
                    }
                  }}
                >
                  🖨 打印 / 另存为 PDF
                </button>
              </div>
              <iframe
                ref={iframeRef}
                className="export-print-frame"
                title="NeuroScalpel 可复算报告打印视图"
                srcDoc={printHtml}
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
