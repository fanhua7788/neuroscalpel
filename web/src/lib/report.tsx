import { createContext, useContext } from "react";
import type { ModelMetaLike, WeightsManifest } from "../engine";
import type { ClockMeta } from "../engine/clockAssets";

export type ReportSpecimen = "intro" | "memory" | "clock" | "global";

export interface ReportEvent {
  ts: string;
  specimen: ReportSpecimen;
  view: string;
  action: string;
  sample?: string;
  params?: Record<string, unknown>;
  result?: Record<string, unknown>;
  denominators?: Record<string, number | string>;
  baseline?: Record<string, unknown>;
  status?: string;
}

export type LogEventInput = Omit<ReportEvent, "ts">;

export const ReportLogContext = createContext<(event: LogEventInput) => void>(() => {});

export function useReportLog(): (event: LogEventInput) => void {
  return useContext(ReportLogContext);
}

export interface ReportMemorySpecimen {
  model: ModelMetaLike["model"] & { params?: number; name?: string };
  checkpointSha256: string;
  weightsManifest: WeightsManifest;
  parity: {
    original30RunsMaxAbsDiff: number;
    extendedMaxAbsDiff: number;
    nodeHardTolerance: number;
    nodeTargetTolerance: number;
  };
  g1: unknown;
  seed: number;
  steps: number;
}

export interface ReportClockSnapshotsMeta {
  earlyLabel: string;
  lateLabel: string;
  runName: string;
  note: string;
}

export interface ReportClockSpecimen {
  meta: ClockMeta;
  snapshots: ReportClockSnapshotsMeta;
  earlyManifest: WeightsManifest;
  earlyCheckpointSha256: string;
  lateManifest: WeightsManifest;
  lateCheckpointSha256: string;
  nodeParity?: { earlyMaxAbsDiff: number; lateMaxAbsDiff: number };
}

export interface ReportHashRow {
  specimen: "memory" | "clock";
  role: string;
  file: string;
  sha256: string;
  kind: "checkpoint" | "weights";
}

export interface ReportClockSplitRow {
  key: "train" | "dev" | "locked_test";
  label: string;
  n_ordered: number;
  n_groups: number;
  early_group_accuracy: number;
  early_ordered_accuracy: number;
  late_group_accuracy: number;
  late_ordered_accuracy: number;
  group_gap_pp: number;
  ordered_gap_pp: number;
  early_legal_prob_sum: number;
  late_legal_prob_sum: number;
}

export interface ReportBenchmarkScope {
  key: string;
  label: string;
  induction_n: number;
  control_n: number;
  seed: number;
  role: string;
  note: string;
}

export interface ReportPayload {
  schemaVersion: number;
  tool: string;
  generatedAt: string;
  browser: {
    userAgent: string;
    language: string;
    timezone: string;
    devicePixelRatio: number;
  };
  specimens: {
    memory: ReportMemorySpecimen;
    clock: ReportClockSpecimen;
  };
  hashTable: ReportHashRow[];
  clockSplitTable: ReportClockSplitRow[];
  benchmarkScopes: {
    sampledReverify: ReportBenchmarkScope;
    projectFullBenchmark: ReportBenchmarkScope;
    note: string;
  };
  activeView: string;
  currentState: Record<string, unknown>;
  events: ReportEvent[];
  scans: Record<string, unknown>;
  boundaries: {
    memory: string[];
    clock: string[];
  };
  reproducibility: Record<string, unknown>;
}

export const CLOCK_SNAPSHOT_LABELS = {
  early: "第 5,000 步",
  late: "第 30,000 步",
} as const;

export function buildHashTable(specimens: ReportPayload["specimens"]): ReportHashRow[] {
  const mem = specimens.memory;
  const clk = specimens.clock;
  const memPath = mem.weightsManifest.source_checkpoint ?? "checkpoints/model.pt";
  const earlyPath =
    clk.earlyManifest.source_checkpoint ??
    clk.meta.freeze?.checkpoints?.early?.path ??
    "checkpoints/clock_math/1L_lr2e-3_wd1.0/step_05000.pt";
  const latePath =
    clk.lateManifest.source_checkpoint ??
    clk.meta.freeze?.checkpoints?.late?.path ??
    "checkpoints/clock_math/1L_lr2e-3_wd1.0/step_30000.pt";
  return [
    {
      specimen: "memory",
      role: "记忆脑 · 训练检查点",
      file: `model.pt（${memPath}）`,
      sha256: mem.checkpointSha256 || "—",
      kind: "checkpoint",
    },
    {
      specimen: "memory",
      role: "记忆脑 · 浏览器权重",
      file: "weights.bin（assets/weights.bin）",
      sha256: mem.weightsManifest.sha256 || "—",
      kind: "weights",
    },
    {
      specimen: "clock",
      role: `时钟脑 · ${CLOCK_SNAPSHOT_LABELS.early} 早 / 记忆快照检查点`,
      file: `step_05000.pt（${earlyPath}）`,
      sha256: clk.earlyCheckpointSha256 || "—",
      kind: "checkpoint",
    },
    {
      specimen: "clock",
      role: `时钟脑 · ${CLOCK_SNAPSHOT_LABELS.early} 浏览器权重`,
      file: "early_step5000.bin（assets/clock_math/early_step5000.bin）",
      sha256: clk.earlyManifest.sha256 || "—",
      kind: "weights",
    },
    {
      specimen: "clock",
      role: `时钟脑 · ${CLOCK_SNAPSHOT_LABELS.late} 晚 / 泛化快照检查点`,
      file: `step_30000.pt（${latePath}）`,
      sha256: clk.lateCheckpointSha256 || "—",
      kind: "checkpoint",
    },
    {
      specimen: "clock",
      role: `时钟脑 · ${CLOCK_SNAPSHOT_LABELS.late} 浏览器权重`,
      file: "late_step30000.bin（assets/clock_math/late_step30000.bin）",
      sha256: clk.lateManifest.sha256 || "—",
      kind: "weights",
    },
  ];
}

export function buildClockSplitTable(clock: ReportClockSpecimen): ReportClockSplitRow[] {
  const defs: Array<{ key: "train" | "dev" | "locked_test"; label: string }> = [
    { key: "train", label: "train · 训练集（已练）" },
    { key: "dev", label: "dev · 开发集（盲题池来源）" },
    { key: "locked_test", label: "locked_test · 封存测试（一次性评估）" },
  ];
  return defs.map(({ key, label }) => {
    const stat = clock.meta.split_summary[key];
    const e = stat.early_step5000;
    const l = stat.late_step30000;
    return {
      key,
      label,
      n_ordered: stat.n_ordered,
      n_groups: stat.n_groups,
      early_group_accuracy: e.group_accuracy,
      early_ordered_accuracy: e.ordered_accuracy,
      late_group_accuracy: l.group_accuracy,
      late_ordered_accuracy: l.ordered_accuracy,
      group_gap_pp: (l.group_accuracy - e.group_accuracy) * 100,
      ordered_gap_pp: (l.ordered_accuracy - e.ordered_accuracy) * 100,
      early_legal_prob_sum: e.legal_prob_sum,
      late_legal_prob_sum: l.legal_prob_sum,
    };
  });
}

export const MEMORY_BOUNDARIES: string[] = [
  "本仪器仅展示一个 73,504 参数的 2 层 4 头极小型 Decoder-only Transformer，在 32 词表、单一 32 环局部规则 + 长程复制的合成数据上训练；结论限定于本合成任务，不声称发现通用大模型机制。",
  "训练 / 开发 / 测试严格隔离（全序列与前缀重合均为 0）；首屏样例 dev_086_2 属于 dev 集（仅用于病例选择），不构成未见测试集证据。288 条 32 环序列是已知局部规则的穷举对照，不是未见验证集。",
  "因果干预口径固定为：z_h 在 W_O 之前的零消融（保留 b_O）与 pred_pos 单点激活移植；Top-5、排名与注意力均由浏览器本地推理（pure-TS 引擎）实时计算，不使用 cases.json 预填数值。",
  "Node 对齐误差用于证明跨运行时数值一致性，不代表浏览器速度；浏览器实测读数随设备、浏览器与缓存环境变化，不把 Node 基准耗时当作浏览器耗时宣传。",
];

export const CLOCK_BOUNDARIES: string[] = [
  "标本 II 是一个 38,240 参数的 1 层 4 头极小型 Decoder-only Transformer，仅学习 (a + b) mod 23 的合成算术任务；结论限定于该合成任务，不声称模型发现通用算术机制。",
  "全部 32 词表做无 mask softmax；Top-1 取 32 词表 argmax，落在 0..22 之外计错；0..22 合法概率质量总和单独记录。组等权准确率按 276 个无序组（对角只计一次）平均，与 529 个有序格数口径严格区分。",
  "train / dev / 封存 locked_test 严格隔离：locked_test 仅在冻结后评估一次（12.73% → 100.00%），盲题池与选择池只来自 train / dev。延迟泛化曲线非单调（12k 首次满分、20k 回落、30k 回升、40k 再降），不宣称永久顿悟。",
  "单头零消融的错题集合重合度低只用于说明各头“错误模式不同”，不宣称某头负责某个频率；23 格表盘仅代表模加法题意，不代表模型内部几何圆环。",
];

function pct(p: number, digits = 2): string {
  return `${(p * 100).toFixed(digits)}%`;
}

function signedPp(pp: number): string {
  return `${pp >= 0 ? "+" : ""}${pp.toFixed(2)} pp`;
}

export function buildReportMarkdown(report: ReportPayload): string {
  const lines: string[] = [];
  const mem = report.specimens.memory;
  const clk = report.specimens.clock;
  const hashRows = report.hashTable?.length ? report.hashTable : buildHashTable(report.specimens);
  const splitRows = report.clockSplitTable?.length
    ? report.clockSplitTable
    : buildClockSplitTable(clk);
  const earlyLabel = clk.snapshots?.earlyLabel ?? CLOCK_SNAPSHOT_LABELS.early;
  const lateLabel = clk.snapshots?.lateLabel ?? CLOCK_SNAPSHOT_LABELS.late;
  const lockedRow = splitRows.find((r) => r.key === "locked_test") ?? null;

  lines.push("# NeuroScalpel 神经标本馆 · 可复算实验报告");
  lines.push("");
  lines.push(`- 生成时间：${report.generatedAt}`);
  lines.push(`- 当前视图：${report.activeView}`);
  lines.push(`- 浏览器：${report.browser.userAgent}`);
  lines.push(`- 报告版本：schema v${report.schemaVersion} · ${report.tool}`);
  lines.push(
    `- 复现种子：memory seed=${mem.seed}, steps=${mem.steps}; clock data_seed=${clk.meta.training.data_seed}, train_seed=${clk.meta.training.train_seed}; probes seed=${report.benchmarkScopes?.sampledReverify?.seed ?? "—"}`,
  );
  lines.push("");
  lines.push("## 1. 双标本模型与权重 SHA-256（全部 6 条）");
  lines.push("");
  lines.push("| 标本 | 角色 / 快照 | 文件 | SHA-256 | 类型 |");
  lines.push("|---|---|---|---|---|");
  for (const row of hashRows) {
    lines.push(
      `| ${row.specimen === "memory" ? "标本 I 记忆脑" : "标本 II 时钟脑"} | ${row.role} | ${row.file} | \`${row.sha256}\` | ${
        row.kind === "checkpoint" ? "训练检查点（记录值）" : "浏览器权重（manifest 记录值，可在科研验真弹窗 crypto.subtle 复核）"
      } |`,
    );
  }
  lines.push("");
  lines.push(
    "以上 6 条（记忆脑 2 条 + 时钟脑 4 条：2 个 .pt 检查点 + 2 个 .bin 浏览器权重）与 JSON 的 `hashTable` 逐条一致。",
  );
  lines.push("");
  lines.push(
    `## 2. 时钟脑 · 同一次训练的两份冻结快照（${earlyLabel} / ${lateLabel}）`,
  );
  lines.push("");
  lines.push(`- 快照标签统一：${earlyLabel}（早 / 记忆快照） ↔ ${lateLabel}（晚 / 泛化快照）`);
  lines.push(
    `- 训练运行：${clk.snapshots?.runName ?? clk.meta.training.run_name} · data_seed=${clk.meta.training.data_seed} · train_seed=${clk.meta.training.train_seed}`,
  );
  lines.push(
    `- 说明：${clk.snapshots?.note ?? "同一次训练中两份冻结快照的可逆切换，不是实时训练或连续倒带。"}`,
  );
  lines.push("");
  lines.push("### 2.1 组等权准确率（276 个无序组，对角只计一次）");
  lines.push("");
  lines.push(`| 口径 | 有序题 / 组 | ${earlyLabel} 组等权 | ${lateLabel} 组等权 | 差值 |`);
  lines.push("|---|---:|---:|---:|---:|");
  for (const row of splitRows) {
    lines.push(
      `| ${row.label} | ${row.n_ordered} / ${row.n_groups} | ${pct(row.early_group_accuracy)} | ${pct(row.late_group_accuracy)} | ${signedPp(row.group_gap_pp)} |`,
    );
  }
  lines.push("");
  lines.push("### 2.2 有序分口径与合法概率质量（529 个有序格）");
  lines.push("");
  lines.push(
    `| 口径 | ${earlyLabel} 有序准确率 | ${lateLabel} 有序准确率 | 差值 | 合法概率质量 Σp[0..22]（${earlyLabel} → ${lateLabel}） |`,
  );
  lines.push("|---|---:|---:|---:|---:|");
  for (const row of splitRows) {
    lines.push(
      `| ${row.label} | ${pct(row.early_ordered_accuracy)} | ${pct(row.late_ordered_accuracy)} | ${signedPp(row.ordered_gap_pp)} | ${row.early_legal_prob_sum.toFixed(4)} → ${row.late_legal_prob_sum.toFixed(4)} |`,
    );
  }
  if (lockedRow) {
    lines.push("");
    lines.push(
      `- 封存 locked_test：组等权 ${pct(lockedRow.early_group_accuracy)} → ${pct(lockedRow.late_group_accuracy)}（${signedPp(lockedRow.group_gap_pp)}）；有序 ${pct(lockedRow.early_ordered_accuracy)} → ${pct(lockedRow.late_ordered_accuracy)}（${signedPp(lockedRow.ordered_gap_pp)}）。`,
    );
  }
  lines.push("");
  lines.push("## 3. 记忆脑 · 两种统计口径严格区隔（50+50 抽样复验 vs 500+288 项目全量基准）");
  lines.push("");
  lines.push("| 口径 | 标识 | 复制题样本 | 顺序对照样本 | 抽样种子 | 定位与边界 |");
  lines.push("|---|---|---:|---:|---:|---|");
  const scopes = report.benchmarkScopes;
  if (scopes?.sampledReverify) {
    const s = scopes.sampledReverify;
    lines.push(
      `| ${s.label} | ${s.key} | ${s.induction_n} | ${s.control_n} | ${s.seed} | ${s.role}。${s.note} |`,
    );
  }
  if (scopes?.projectFullBenchmark) {
    const f = scopes.projectFullBenchmark;
    lines.push(
      `| ${f.label} | ${f.key} | ${f.induction_n} | ${f.control_n} | ${f.seed} | ${f.role}。${f.note} |`,
    );
  }
  lines.push("");
  lines.push(
    `- 口径说明：${scopes?.note ?? "记忆脑存在两种统计口径：50+50 抽样复验用于关卡内复验与押注，500+288 为项目全量基准，二者不得合并。"}`,
  );
  lines.push("");
  lines.push("## 4. Node 跨运行时对齐（非浏览器速度）");
  lines.push("");
  lines.push("| 检查项 | max abs logit diff | 门槛 |");
  lines.push("|---|---:|---:|");
  lines.push(
    `| 记忆脑原始 30 runs | ${mem.parity.original30RunsMaxAbsDiff.toExponential(2)} | < ${mem.parity.nodeHardTolerance} / 目标 < ${mem.parity.nodeTargetTolerance} |`,
  );
  lines.push(
    `| 记忆脑扩展（含 headScales 边界） | ${mem.parity.extendedMaxAbsDiff.toExponential(2)} | < ${mem.parity.nodeHardTolerance} / 目标 < ${mem.parity.nodeTargetTolerance} |`,
  );
  lines.push(
    `| 时钟脑 ${earlyLabel}（529 题） | ${(clk.nodeParity?.earlyMaxAbsDiff ?? 9.8238e-6).toExponential(2)} | < 1e-4 / 目标 < 1e-5 |`,
  );
  lines.push(
    `| 时钟脑 ${lateLabel}（529 题） | ${(clk.nodeParity?.lateMaxAbsDiff ?? 7.7318e-6).toExponential(2)} | < 1e-4 / 目标 < 1e-5 |`,
  );
  lines.push("");
  lines.push("## 5. 当前状态与输入参数快照");
  lines.push("");
  lines.push("```json");
  lines.push(JSON.stringify(report.currentState, null, 2));
  lines.push("```");
  lines.push("");
  lines.push("## 6. 操作栈、参数快照与判断记录");
  lines.push("");
  lines.push(
    `- 共 ${report.events.length} 条事件，按时间递增完整记录（用户实际操作栈）；每条包含 params / result / denominators / baseline 参数快照。`,
  );
  lines.push("");
  if (report.events.length === 0) {
    lines.push("（本次会话尚无记录的操作）");
  } else {
    lines.push("| # | 时间 | 标本 | 视图 | 操作 | 样本 | 参数/结果 | 状态 |");
    lines.push("|---:|---|---|---|---|---|---|---|");
    report.events.forEach((e, i) => {
      const detail = JSON.stringify({
        params: e.params ?? null,
        result: e.result ?? null,
        sample: e.sample ?? null,
        denominators: e.denominators ?? null,
        baseline: e.baseline ?? null,
      });
      lines.push(
        `| ${i + 1} | ${e.ts} | ${e.specimen} | ${e.view} | ${e.action} | ${e.sample ?? "—"} | \`${detail.replace(/\|/g, "\\|")}\` | ${e.status ?? "—"} |`,
      );
    });
  }
  lines.push("");
  lines.push("## 7. 批量扫描完成状态");
  lines.push("");
  lines.push("```json");
  lines.push(JSON.stringify(report.scans, null, 2));
  lines.push("```");
  lines.push("");
  lines.push("## 8. 复现口径与引擎声明");
  lines.push("");
  lines.push(
    `- 记忆脑模型：${mem.model.name ?? "NeuroScalpel-Tiny-2L4H"} · ${mem.model.params ?? "—"} 参数 · seed=${mem.seed} · steps=${mem.steps}`,
  );
  lines.push(
    `- 时钟脑模型：${clk.meta.model.name ?? "Clock-Math-1L4H"} · ${clk.meta.model.params ?? "—"} 参数 · 同一次训练的两份冻结快照（${earlyLabel} / ${lateLabel}）`,
  );
  lines.push("");
  lines.push("```json");
  lines.push(JSON.stringify(report.reproducibility, null, 2));
  lines.push("```");
  lines.push("");
  lines.push("## 9. 诚实的科学边界声明");
  lines.push("");
  lines.push("### 标本 I · 记忆脑");
  for (const b of report.boundaries.memory) lines.push(`- ${b}`);
  lines.push("");
  lines.push("### 标本 II · 时钟脑");
  for (const b of report.boundaries.clock) lines.push(`- ${b}`);
  lines.push("");
  lines.push("---");
  lines.push(
    "本报告中的全部概率、矩阵、消融与增益读数均由浏览器本地推理（pure-TS 引擎）实时计算；JSON 版本包含全部事件与参数快照，以及与本 Markdown 逐项同源的 hashTable / clockSplitTable / benchmarkScopes，可在同一模型权重与输入下复算。",
  );
  return lines.join("\n");
}

function splitMdTableRow(row: string): string[] {
  return row
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split(/(?<!\\)\|/)
    .map((cell) => cell.trim().replace(/\\\|/g, "|").replace(/^`([\s\S]*)`$/, "$1"));
}

export function buildReportPrintHtml(report: ReportPayload): string {
  const md = buildReportMarkdown(report);
  const esc = (s: string) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const inline = (s: string) =>
    esc(s)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");

  const blocks = md.split("\n\n").map((block) => {
    if (block.startsWith("# ")) return `<h1>${esc(block.slice(2))}</h1>`;
    if (block.startsWith("## ")) return `<h2>${esc(block.slice(3))}</h2>`;
    if (block.startsWith("### ")) return `<h3>${esc(block.slice(4))}</h3>`;
    if (block.startsWith("```")) {
      const body = block.replace(/^```[a-z]*\n?/, "").replace(/```$/, "");
      return `<pre>${esc(body)}</pre>`;
    }
    if (block.startsWith("|")) {
      const rawRows = block
        .split("\n")
        .map((r) => r.trim())
        .filter(Boolean)
        .filter((r) => !/^\|[-: |]+\|$/.test(r));
      const rows = rawRows.map(splitMdTableRow);
      if (rows.length === 0) return "";
      const [head, ...body] = rows;
      const isEventTable = head.includes("操作") && head.some((h) => h.includes("参数/结果"));
      if (isEventTable) {
        return `<div class="event-blocks">${body
          .map(
            (r) =>
              `<div class="event-block">${head
                .map(
                  (h, i) =>
                    `<div class="kv"><span class="k">${esc(h)}</span><span class="v">${inline(
                      r[i] ?? "",
                    )}</span></div>`,
                )
                .join("")}</div>`,
          )
          .join("")}</div>`;
      }
      return `<div class="table-wrap"><table><thead><tr>${head
        .map((c) => `<th>${esc(c)}</th>`)
        .join("")}</tr></thead><tbody>${body
        .map(
          (r) =>
            `<tr>${r
              .map(
                (c, i) =>
                  `<td data-label="${esc(head[i] ?? "")}">${inline(c)}</td>`,
              )
              .join("")}</tr>`,
        )
        .join("")}</tbody></table></div>`;
    }
    if (block.startsWith("- ")) {
      return `<ul>${block
        .split("\n")
        .map((l) => `<li>${inline(l.replace(/^- /, ""))}</li>`)
        .join("")}</ul>`;
    }
    return `<p>${inline(block)}</p>`;
  });

  return `<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>NeuroScalpel 可复算实验报告</title><style>
@page{size:A4;margin:10mm}
*{box-sizing:border-box}
html,body{max-width:100%;overflow-x:hidden}
body{font-family:"Segoe UI","Microsoft YaHei",sans-serif;color:#111;margin:28px;font-size:12px;line-height:1.55;overflow-wrap:anywhere}
h1{font-size:20px;line-height:1.25;margin:0 0 8px}
h2{font-size:15px;border-bottom:1px solid #999;padding-bottom:3px;margin:20px 0 8px;page-break-after:avoid}
h3{font-size:13px;margin:12px 0 6px;page-break-after:avoid}
p,li{overflow-wrap:anywhere;word-break:break-word}
ul{padding-left:18px;margin:6px 0}
code{font-family:Consolas,"Courier New",monospace;font-size:0.94em}
pre{background:#f4f4f4;padding:8px;font-size:9.5px;line-height:1.45;white-space:pre-wrap;word-break:break-word;overflow-wrap:anywhere;max-width:100%;border-radius:3px;margin:6px 0}
.table-wrap{width:100%;max-width:100%;overflow-x:auto;-webkit-overflow-scrolling:touch;margin:8px 0}
table{border-collapse:collapse;width:100%;table-layout:fixed;font-size:9.5px;margin:0}
th,td{border:1px solid #bbb;padding:3px 4px;text-align:left;vertical-align:top;white-space:normal;word-break:break-word;overflow-wrap:anywhere}
th{background:#f4f4f4;font-weight:700}
thead{display:table-header-group}
tr{page-break-inside:avoid}
.event-blocks{display:flex;flex-direction:column;gap:6px;margin:8px 0}
.event-block{border:1px solid #bbb;border-radius:4px;padding:6px 8px;page-break-inside:avoid}
.event-block .kv{display:grid;grid-template-columns:110px minmax(0,1fr);gap:6px;font-size:9.5px;padding:1px 0}
.event-block .k{font-weight:700;color:#333}
.event-block .v{white-space:pre-wrap;word-break:break-word;overflow-wrap:anywhere}
@media (max-width:760px){
  body{margin:10px;font-size:11px}
  h1{font-size:17px}h2{font-size:14px}
  .table-wrap{overflow:visible}
  table,thead,tbody,tr,th,td{display:block;width:100%}
  thead{display:none}
  tr{border:1px solid #bbb;border-radius:4px;padding:5px 6px;margin-bottom:6px;page-break-inside:avoid}
  td{border:0;padding:2px 0}
  td::before{content:attr(data-label) "：";font-weight:700}
  td:empty{display:none}
  .event-block .kv{grid-template-columns:1fr;gap:1px}
  pre{font-size:9px}
}
@media print{
  body{margin:0;font-size:10.5px;-webkit-print-color-adjust:exact;print-color-adjust:exact}
  .table-wrap{overflow:visible}
  table{font-size:8.5px;table-layout:fixed}
  th,td{word-break:break-word;overflow-wrap:anywhere}
  .event-block{page-break-inside:avoid}
  h2,h3{page-break-after:avoid}
}
</style></head><body>${blocks.join("\n")}</body></html>`;
}
