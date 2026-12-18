import { useCallback, useEffect, useRef, useState } from "react";

import { assetUrl, fetchEngineAssets } from "./engine/assets";
import type { LoadedEngineAssets } from "./engine/assets";
import type { ForwardOptions, ForwardResult } from "./engine";
import { fetchClockAssets } from "./engine/clockAssets";
import type { LoadedClockAssets } from "./engine/clockAssets";
import type { CasesFile } from "./lib/scene";
import { CONTROL_CASE_ID, MAIN_CASE_ID } from "./lib/scene";
import type { EvalProbesFile } from "./lib/probes";
import type { TokenAppearance } from "./lib/tokens";
import { TopBar } from "./components/TopBar";
import type { AppTab } from "./components/TopBar";
import { Intro } from "./components/Intro";
import { MemoryBrain } from "./components/MemoryBrain";
import { ClockBrain } from "./components/ClockBrain";
import { HelpModal } from "./components/HelpModal";
import { VerifyModal } from "./components/VerifyModal";
import { ExportReportModal } from "./components/ExportReportModal";
import type { ReportEvent, ReportPayload } from "./lib/report";
import {
  CLOCK_BOUNDARIES,
  CLOCK_SNAPSHOT_LABELS,
  MEMORY_BOUNDARIES,
  ReportLogContext,
  buildClockSplitTable,
  buildHashTable,
} from "./lib/report";
import type { LogEventInput, ReportSpecimen } from "./lib/report";

interface BootData {
  memory: LoadedEngineAssets;
  casesFile: CasesFile;
  probes: EvalProbesFile;
  mainCase: CasesFile["cases"][number];
  controlCase: CasesFile["cases"][number];
  clock: LoadedClockAssets;
}

async function fetchJsonFile<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${url}: HTTP ${res.status}`);
  return (await res.json()) as T;
}

function tabToSpecimen(tab: AppTab): ReportSpecimen {
  if (tab === "memory") return "memory";
  if (tab === "clock") return "clock";
  return "intro";
}

function tabViewLabel(tab: AppTab): string {
  if (tab === "memory") return "标本 I · 记忆脑";
  if (tab === "clock") return "标本 II · 时钟脑";
  return "开场实验《多接一根线》";
}

export default function App() {
  const [tab, setTab] = useState<AppTab>("intro");
  const [visitedTabs, setVisitedTabs] = useState<Record<AppTab, boolean>>({
    intro: true,
    memory: false,
    clock: false,
  });
  const [appearance, setAppearance] = useState<TokenAppearance>("pattern");
  const [boot, setBoot] = useState<BootData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [helpOpen, setHelpOpen] = useState(false);
  const [helpMounted, setHelpMounted] = useState(false);
  const [verifyOpen, setVerifyOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [exportPayload, setExportPayload] = useState<ReportPayload | null>(null);
  const [lastMatrixMs, setLastMatrixMs] = useState<number | null>(null);

  const perfRef = useRef<{
    loadMs: number | null;
    lastForwardMs: number | null;
    lastClickMs: number | null;
    actionStart: number | null;
  }>({ loadMs: null, lastForwardMs: null, lastClickMs: null, actionStart: null });
  const [modalPerf, setModalPerf] = useState<{
    loadMs: number | null;
    lastForwardMs: number | null;
    lastClickMs: number | null;
  }>({ loadMs: null, lastForwardMs: null, lastClickMs: null });

  const eventsRef = useRef<ReportEvent[]>([]);

  const logEvent = useCallback((event: LogEventInput) => {
    const entry: ReportEvent = {
      ...event,
      ts: new Date().toISOString(),
    };
    eventsRef.current = [...eventsRef.current, entry];
    if (
      entry.specimen === "clock" &&
      typeof entry.result?.elapsedMs === "number" &&
      /矩阵/.test(entry.action)
    ) {
      setLastMatrixMs(entry.result.elapsedMs as number);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const tLoad0 = performance.now();
        const [memory, casesFile, probes, clock] = await Promise.all([
          fetchEngineAssets(),
          fetchJsonFile<CasesFile>(assetUrl("cases.json")),
          fetchJsonFile<EvalProbesFile>(assetUrl("eval_probes.json")),
          fetchClockAssets(),
        ]);
        const mainCase = casesFile.cases.find((c) => c.case_id === MAIN_CASE_ID);
        const controlCase = casesFile.cases.find((c) => c.case_id === CONTROL_CASE_ID);
        if (!mainCase) throw new Error(`cases.json 缺少 ${MAIN_CASE_ID}`);
        if (!controlCase) throw new Error(`cases.json 缺少 ${CONTROL_CASE_ID}`);
        if (!mainCase.tokens_corrupted) throw new Error(`${MAIN_CASE_ID} 缺少 corrupted 序列`);
        if (cancelled) return;
        perfRef.current.loadMs = performance.now() - tLoad0;
        setBoot({ memory, casesFile, probes, mainCase, controlCase, clock });
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const changeTab = useCallback(
    (next: AppTab) => {
      if (next === tab) return;
      setTab(next);
      setVisitedTabs((prev) => (prev[next] ? prev : { ...prev, [next]: true }));
      logEvent({
        specimen: "global",
        view: "顶栏导航",
        action: `切换主入口 → ${tabViewLabel(next)}`,
        params: { from: tab, to: next },
        status: "导航",
      });
    },
    [tab, logEvent],
  );

  const beginAction = useCallback(() => {
    perfRef.current.actionStart = performance.now();
  }, []);

  const finishAction = useCallback(() => {
    const start = perfRef.current.actionStart;
    if (start == null) return;
    perfRef.current.actionStart = null;
    requestAnimationFrame(() => {
      perfRef.current.lastClickMs = performance.now() - start;
    });
  }, []);

  const runForward = useCallback(
    (tokens: readonly number[], options?: ForwardOptions): ForwardResult => {
      if (!boot) throw new Error("模型尚未加载完成");
      const t0 = performance.now();
      const res = boot.memory.engine.forward(tokens, options);
      perfRef.current.lastForwardMs = performance.now() - t0;
      return res;
    },
    [boot],
  );

  const recordForwardMs = useCallback((ms: number) => {
    perfRef.current.lastForwardMs = ms;
  }, []);

  const openVerify = useCallback(() => {
    setModalPerf({
      loadMs: perfRef.current.loadMs,
      lastForwardMs: perfRef.current.lastForwardMs,
      lastClickMs: perfRef.current.lastClickMs,
    });
    logEvent({ specimen: "global", view: "科研验真", action: "打开双标本科研验真弹窗", status: "只读" });
    setVerifyOpen(true);
  }, [logEvent]);

  const openHelp = useCallback(() => {
    logEvent({ specimen: "global", view: "帮助", action: "打开帮助 / 五步带练", status: "只读" });
    setHelpMounted(true);
    setHelpOpen(true);
  }, [logEvent]);

  const openExport = useCallback(() => {
    if (!boot) return;
    const events = eventsRef.current;
    const lastMemoryEvent = [...events].reverse().find((e) => e.specimen === "memory" || e.specimen === "intro") ?? null;
    const lastClockEvent = [...events].reverse().find((e) => e.specimen === "clock") ?? null;
    const scanEvents = events.filter((e) => /扫描|复验|解剖|矩阵/.test(e.action));
    const meta = boot.memory.meta as unknown as {
      checkpoint_sha256?: string;
      g1?: unknown;
      model: BootData["memory"]["meta"]["model"] & { params?: number };
    };
    const specimens: ReportPayload["specimens"] = {
      memory: {
        model: meta.model,
        checkpointSha256:
          boot.memory.manifest.source_checkpoint_sha256 ?? meta.checkpoint_sha256 ?? "—",
        weightsManifest: boot.memory.manifest,
        parity: {
          original30RunsMaxAbsDiff: 2.946e-6,
          extendedMaxAbsDiff: 7.612e-6,
          nodeHardTolerance: 1e-4,
          nodeTargetTolerance: 1e-5,
        },
        g1: meta.g1 ?? null,
        seed: Number(boot.memory.meta.seed ?? 1337),
        steps: Number(boot.memory.meta.steps ?? 60000),
      },
      clock: {
        meta: boot.clock.meta,
        snapshots: {
          earlyLabel: CLOCK_SNAPSHOT_LABELS.early,
          lateLabel: CLOCK_SNAPSHOT_LABELS.late,
          runName: boot.clock.meta.training.run_name,
          note: "同一次训练中两份冻结快照的可逆切换（第 5,000 步 ↔ 第 30,000 步），不是浏览器实时训练或连续倒带。",
        },
        earlyManifest: boot.clock.early.manifest,
        earlyCheckpointSha256: boot.clock.early.checkpointSha256,
        lateManifest: boot.clock.late.manifest,
        lateCheckpointSha256: boot.clock.late.checkpointSha256,
        nodeParity: { earlyMaxAbsDiff: 9.8238e-6, lateMaxAbsDiff: 7.7318e-6 },
      },
    };
    const hashTable = buildHashTable(specimens);
    const clockSplitTable = buildClockSplitTable(specimens.clock);
    const fullTables = boot.probes.official_full_tables;
    const scanItems = scanEvents.map((e) => ({
      ts: e.ts,
      specimen: e.specimen,
      view: e.view,
      action: e.action,
      sample: e.sample ?? null,
      params: e.params ?? null,
      result: e.result ?? null,
      denominators: e.denominators ?? null,
      status: e.status ?? null,
    }));
    const scanStarted = scanEvents.filter((e) => /开始/.test(e.status ?? "")).length;
    const scanCompleted = scanEvents.filter((e) => /完成/.test(e.status ?? "")).length;
    const scanCancelled = scanEvents.filter((e) => /取消/.test(e.status ?? "")).length;
    const payload: ReportPayload = {
      schemaVersion: 7,
      tool: "NeuroScalpel 双标本神经馆 · Session 7C",
      generatedAt: new Date().toISOString(),
      browser: {
        userAgent: typeof navigator !== "undefined" ? navigator.userAgent : "unknown",
        language: typeof navigator !== "undefined" ? navigator.language : "unknown",
        timezone:
          typeof Intl !== "undefined" ? Intl.DateTimeFormat().resolvedOptions().timeZone : "unknown",
        devicePixelRatio: typeof window !== "undefined" ? window.devicePixelRatio : 1,
      },
      specimens,
      hashTable,
      clockSplitTable,
      benchmarkScopes: {
        sampledReverify: {
          key: "sampled_50_50",
          label: "50+50 抽样复验",
          induction_n: boot.probes.induction_probes.length,
          control_n: boot.probes.control_probes.length,
          seed: boot.probes.seed,
          role: "挑战第一轮「同一批 100 条样本复验」与第二轮「双解押注」共用",
          note: "固定种子抽样的 50 条复制探针 + 50 条固定顺序对照；不是 500+288 项目全量基准。",
        },
        projectFullBenchmark: {
          key: "full_500_288",
          label: "项目全量基准（500+288）",
          induction_n: fullTables?.test_ind_500?.n_sequences ?? 500,
          control_n: fullTables?.control_exhaustive_288?.n_sequences ?? 288,
          seed: boot.probes.seed,
          role: "项目全量基准对照（500 条 test_ind + 288 条穷举对照）",
          note: "仅作全量基准对照；不与 50+50 抽样复验混算或合并分母。",
        },
        note: "记忆脑存在两种统计口径，必须严格区隔：50+50 抽样复验用于关卡内复验与押注，500+288 为项目全量基准；二者不得合并或混算分母。",
      },
      activeView: tabViewLabel(tab),
      currentState: {
        activeTab: tab,
        activeSpecimen: tabToSpecimen(tab),
        appearanceMode: appearance,
        intro: {
          sample: boot.mainCase.case_id,
          pred_pos: boot.mainCase.pred_pos,
          target_tok: boot.mainCase.target_tok,
          src_b_pos: boot.mainCase.src_b_pos ?? null,
          changed_token:
            boot.mainCase.tokens_corrupted && boot.mainCase.src_b_pos != null
              ? boot.mainCase.tokens_corrupted[boot.mainCase.src_b_pos]
              : null,
        },
        memory: {
          cases: boot.casesFile.cases.map((c) => c.case_id),
          main_case: MAIN_CASE_ID,
          control_case: CONTROL_CASE_ID,
          last_event: lastMemoryEvent,
        },
        clock: {
          task: boot.clock.meta.task,
          snapshots: {
            early: CLOCK_SNAPSHOT_LABELS.early,
            late: CLOCK_SNAPSHOT_LABELS.late,
          },
          train_ordered: boot.clock.meta.split_summary.train.n_ordered,
          dev_ordered: boot.clock.meta.split_summary.dev.n_ordered,
          locked_test_ordered: boot.clock.meta.split_summary.locked_test.n_ordered,
          last_event: lastClockEvent,
        },
        last_event: events.length ? events[events.length - 1] : null,
      },
      events,
      scans: {
        description: "批量扫描与实时矩阵事件（包含 runId/specimenId、完成/取消状态、实际分母）",
        count: scanEvents.length,
        items: scanItems,
        completion: {
          started: scanStarted,
          completed: scanCompleted,
          cancelled: scanCancelled,
          other: Math.max(
            0,
            scanEvents.length - scanStarted - scanCompleted - scanCancelled,
          ),
        },
        lastMatrixMs,
      },
      boundaries: {
        memory: MEMORY_BOUNDARIES,
        clock: CLOCK_BOUNDARIES,
      },
      reproducibility: {
        memory_seed: boot.memory.meta.seed ?? 1337,
        memory_steps: boot.memory.meta.steps ?? 60000,
        clock_data_seed: boot.clock.meta.training.data_seed,
        clock_train_seed: boot.clock.meta.training.train_seed,
        clock_probe_interval: boot.probes.seed,
        clock_snapshot_labels: CLOCK_SNAPSHOT_LABELS,
        forward_kernel: "web/src/engine/forward.ts (pure-TS FP32, explicit attention, untouched)",
        inference_mode: "browser live only, no precomputed predictions",
        clock_vocab_softmax: "all 32 tokens, NO masking",
        clock_accuracy_conventions: boot.clock.meta.metric_conventions,
      },
    };
    setExportPayload(payload);
    logEvent({
      specimen: "global",
      view: "导出报告",
      action: "生成可复算实验报告",
      params: { events: events.length, activeTab: tab },
      status: "已生成",
    });
    setExportOpen(true);
  }, [boot, tab, appearance, lastMatrixMs, logEvent]);

  return (
    <ReportLogContext.Provider value={logEvent}>
      <div className="app ns-app">
        <TopBar
          tab={tab}
          onTabChange={changeTab}
          appearance={appearance}
          onAppearanceChange={setAppearance}
          onOpenHelp={openHelp}
          onOpenVerify={openVerify}
          onOpenExport={openExport}
        />

        {!boot ? (
          <main className="stage-loading">
            <div className="panel loading-panel ns-loading">
              {error ? (
                <>
                  <div className="loading-title">加载失败</div>
                  <div className="loading-sub mono">{error}</div>
                </>
              ) : (
                <>
                  <div className="loading-title">正在启动双标本神经示波引擎…</div>
                  <div className="loading-sub">
                    加载锁定权重 weights.bin、时钟脑 early/late 快照、病例与冻结探针；所有预测、矩阵与消融均由浏览器本地推理实时计算
                  </div>
                </>
              )}
            </div>
          </main>
        ) : (
          <>
            {/* Cross-museum keep-alive: each main pane mounts on first visit, then stays mounted hidden. */}
            {visitedTabs.intro && (
              <div className="tab-pane" hidden={tab !== "intro"}>
                <Intro
                  engine={boot.memory.engine}
                  mainCase={boot.mainCase}
                  onEnterMemory={() => changeTab("memory")}
                  onEnterClock={() => changeTab("clock")}
                />
              </div>
            )}
            {visitedTabs.memory && (
              <div className="tab-pane" hidden={tab !== "memory"}>
                <MemoryBrain
                  engine={boot.memory.engine}
                  casesFile={boot.casesFile}
                  probes={boot.probes}
                  meta={boot.memory.meta}
                  appearance={appearance}
                  runForward={runForward}
                  recordForwardMs={recordForwardMs}
                />
              </div>
            )}
            {visitedTabs.clock && (
              <div className="tab-pane" hidden={tab !== "clock"}>
                <ClockBrain clock={boot.clock} />
              </div>
            )}
          </>
        )}

        {helpMounted && boot && (
          <HelpModal
            open={helpOpen}
            engine={boot.memory.engine}
            meta={boot.memory.meta}
            mainCase={boot.mainCase}
            controlCase={boot.controlCase}
            appearance={appearance}
            runForward={runForward}
            beginAction={beginAction}
            finishAction={finishAction}
            onClose={() => setHelpOpen(false)}
          />
        )}

        {verifyOpen && boot && (
          <VerifyModal
            memoryManifest={boot.memory.manifest}
            memoryMeta={boot.memory.meta}
            memoryBuffer={boot.memory.weightsBuffer}
            clockMeta={boot.clock.meta}
            clockEarly={boot.clock.early}
            clockLate={boot.clock.late}
            clockSplits={boot.clock.splits}
            loadMs={modalPerf.loadMs}
            lastForwardMs={modalPerf.lastForwardMs}
            lastClickMs={modalPerf.lastClickMs}
            lastMatrixMs={lastMatrixMs}
            onClose={() => setVerifyOpen(false)}
          />
        )}

        {exportOpen && exportPayload && (
          <ExportReportModal payload={exportPayload} onClose={() => setExportOpen(false)} />
        )}
      </div>
    </ReportLogContext.Provider>
  );
}
