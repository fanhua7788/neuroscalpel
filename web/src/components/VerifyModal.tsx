import { useEffect, useMemo, useRef, useState } from "react";

import type { ModelMetaLike, WeightsManifest } from "../engine";
import type { ClockEngineAsset, ClockMeta, ClockSplitsFile } from "../engine/clockAssets";
import { formatBytes, formatMs } from "../lib/analysis";
import { CLOCK_BOUNDARIES, MEMORY_BOUNDARIES } from "../lib/report";

interface VerifyModalProps {
  memoryManifest: WeightsManifest;
  memoryMeta: ModelMetaLike;
  memoryBuffer: ArrayBuffer;
  clockMeta: ClockMeta;
  clockEarly: ClockEngineAsset;
  clockLate: ClockEngineAsset;
  clockSplits: ClockSplitsFile;
  loadMs: number | null;
  lastForwardMs: number | null;
  lastClickMs: number | null;
  lastMatrixMs: number | null;
  onClose: () => void;
}

type ShaStatus = "pending" | "match" | "mismatch" | "unavailable";

async function sha256Hex(buffer: ArrayBuffer): Promise<string | null> {
  const subtle = typeof crypto !== "undefined" ? crypto.subtle : undefined;
  if (!subtle) return null;
  const digest = await subtle.digest("SHA-256", buffer);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function shortSha(sha: string): string {
  return sha.length > 16 ? `${sha.slice(0, 16)}…` : sha;
}

function formatSci(v: number | undefined): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  return v.toExponential(2);
}

interface G1Criterion {
  id?: string;
  criterion?: string;
  measured?: string;
  threshold?: string;
  pass?: boolean;
}

interface G1Meta {
  current_verdict?: string;
  g1_v2?: { verdict?: string; criteria?: G1Criterion[] };
  g1_v1_original_single_head?: {
    verdict?: string;
    details?: { best_single_head?: { head?: string; ind_mean_signed_drop_pp?: number } };
  };
}

function ShaBadge({ status }: { status: ShaStatus }) {
  const label: Record<ShaStatus, string> = {
    pending: "浏览器 SHA-256 复核中…",
    match: "crypto.subtle 复核：一致",
    mismatch: "crypto.subtle 复核：不一致",
    unavailable: "环境不支持 crypto.subtle",
  };
  return <span className={`sha-check ${status}`}>{label[status]}</span>;
}

export function VerifyModal({
  memoryManifest,
  memoryMeta,
  memoryBuffer,
  clockMeta,
  clockEarly,
  clockLate,
  clockSplits,
  loadMs,
  lastForwardMs,
  lastClickMs,
  lastMatrixMs,
  onClose,
}: VerifyModalProps) {
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const [sha, setSha] = useState<{
    memory: ShaStatus;
    early: ShaStatus;
    late: ShaStatus;
  }>({ memory: "pending", early: "pending", late: "pending" });
  const [clockLegal, setClockLegal] = useState<{
    status: "running" | "done";
    early: number;
    late: number;
    n: number;
    elapsedMs: number;
  } | null>(null);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    closeBtnRef.current?.focus();
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  useEffect(() => {
    let cancelled = false;
    const check = async (buf: ArrayBuffer, expected: string) => {
      try {
        const hex = await sha256Hex(buf);
        if (hex == null) return "unavailable" as ShaStatus;
        return hex === expected ? ("match" as ShaStatus) : ("mismatch" as ShaStatus);
      } catch {
        return "unavailable" as ShaStatus;
      }
    };
    (async () => {
      const [memory, early, late] = await Promise.all([
        check(memoryBuffer, memoryManifest.sha256),
        check(clockEarly.buffer, clockEarly.manifest.sha256),
        check(clockLate.buffer, clockLate.manifest.sha256),
      ]);
      if (!cancelled) setSha({ memory, early, late });
    })();
    return () => {
      cancelled = true;
    };
  }, [memoryBuffer, memoryManifest.sha256, clockEarly, clockLate]);

  // Browser-live 0..22 legal probability mass on the dev split (106 ordered problems).
  useEffect(() => {
    let cancelled = false;
    const timer = window.setTimeout(() => {
      if (cancelled) return;
      const t0 = performance.now();
      const problems = clockSplits.splits.dev;
      let earlySum = 0;
      let lateSum = 0;
      const V = 32;
      for (const p of problems) {
        const re = clockEarly.engine.forward(p.tokens);
        const rl = clockLate.engine.forward(p.tokens);
        for (let i = 0; i < 23; i++) {
          earlySum += re.probs[2 * V + i];
          lateSum += rl.probs[2 * V + i];
        }
      }
      const elapsedMs = performance.now() - t0;
      if (!cancelled) {
        setClockLegal({
          status: "done",
          early: earlySum / Math.max(1, problems.length),
          late: lateSum / Math.max(1, problems.length),
          n: problems.length,
          elapsedMs,
        });
      }
    }, 30);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [clockEarly, clockLate, clockSplits]);

  const m = memoryMeta as ModelMetaLike & {
    checkpoint_sha256?: string;
    parity_max_abs_diff?: number;
    parity_max_abs_diff_probs?: number;
    parity_max_abs_diff_attention?: number;
    parity_status?: string;
    g1?: G1Meta;
    model: ModelMetaLike["model"] & { params?: number };
  };
  const memCheckpointSha = memoryManifest.source_checkpoint_sha256 ?? m.checkpoint_sha256 ?? "—";
  const memWeightsSha = memoryManifest.sha256;
  const earlyCheckpointSha =
    clockEarly.manifest.source_checkpoint_sha256 ?? clockMeta.weights.early.source_checkpoint_sha256;
  const lateCheckpointSha =
    clockLate.manifest.source_checkpoint_sha256 ?? clockMeta.weights.late.source_checkpoint_sha256;
  const earlyWeightsSha = clockEarly.manifest.sha256;
  const lateWeightsSha = clockLate.manifest.sha256;
  const g1 = m.g1;
  const criteria = g1?.g1_v2?.criteria ?? [];
  const g1v2Verdict = g1?.g1_v2?.verdict ?? g1?.current_verdict ?? "—";
  const g1v1Verdict = g1?.g1_v1_original_single_head?.verdict ?? "—";
  const bestSingle = g1?.g1_v1_original_single_head?.details?.best_single_head;
  const bestDrop =
    typeof bestSingle?.ind_mean_signed_drop_pp === "number"
      ? `${bestSingle.ind_mean_signed_drop_pp.toFixed(2)} pp`
      : "—";

  const memoryPrev = 2.946e-6;
  const memoryExt = 7.612e-6;
  const clockEarlyNode = 9.8238e-6;
  const clockLateNode = 7.7318e-6;
  const nodeOriginal = m.parity_max_abs_diff ?? memoryPrev;

  const split = clockMeta.split_summary;
  const lockedGap = split.locked_test.early_vs_late?.group_accuracy_gap_pp ?? 87.2727;
  const summaryLegal = useMemo(
    () => ({
      early: split.dev.early_step5000.legal_prob_sum,
      late: split.dev.late_step30000.legal_prob_sum,
    }),
    [split],
  );

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="modal-panel verify-panel" role="dialog" aria-modal="true" aria-labelledby="verify-title">
        <div className="modal-head">
          <div>
            <div className="modal-kicker">RESEARCH VERIFICATION · 双标本科研验真</div>
            <h2 id="verify-title">科研验真 · 哈希 / 对齐 / 合法质量 / 科学边界</h2>
          </div>
          <button
            type="button"
            ref={closeBtnRef}
            className="modal-close"
            onClick={onClose}
            aria-label="关闭科研验真"
          >
            ×
          </button>
        </div>
        <div className="modal-body">
          <section className="verify-block" aria-label="双标本双哈希">
            <h3 className="verify-h3">① 双标本检查点 / 权重双 SHA-256</h3>
            <div className="verify-hash-grid">
              <article className="hash-card">
                <div className="hash-kicker">标本 I · 检查点 model.pt</div>
                <div className="hash-file mono">checkpoints/model.pt</div>
                <div className="hash-short mono">{shortSha(memCheckpointSha)}</div>
                <div className="hash-full mono">{memCheckpointSha}</div>
                <p className="hash-desc">
                  2L×4H · d_model={m.model.d_model} · {typeof m.model.params === "number" ? m.model.params.toLocaleString("en-US") : "73,504"}{" "}
                  参数 · seed={m.seed ?? 1337} · {m.steps ?? 60000} steps（阶段一锁定，未重训）。
                </p>
              </article>
              <article className="hash-card">
                <div className="hash-kicker">标本 I · 浏览器权重 weights.bin</div>
                <div className="hash-file mono">assets/weights.bin</div>
                <div className="hash-short mono">{shortSha(memWeightsSha)}</div>
                <div className="hash-full mono">{memWeightsSha}</div>
                <p className="hash-desc">
                  小端序 float32 · {memoryManifest.num_tensors} 张量 ·{" "}
                  {memoryManifest.total_elements.toLocaleString("en-US")} 浮点数 ·{" "}
                  {formatBytes(memoryManifest.byteLength)}。
                </p>
                <ShaBadge status={sha.memory} />
              </article>
              <article className="hash-card">
                <div className="hash-kicker">标本 II · early 检查点 step_05000.pt</div>
                <div className="hash-file mono">checkpoints/clock_math/…/step_05000.pt</div>
                <div className="hash-short mono">{shortSha(earlyCheckpointSha)}</div>
                <div className="hash-full mono">{earlyCheckpointSha}</div>
                <p className="hash-desc">
                  1L×4H · {clockMeta.model.params?.toLocaleString("en-US")} 参数 · seed=
                  {clockMeta.training.train_seed} · step {clockEarly.step}（早 / 记忆版）。
                </p>
              </article>
              <article className="hash-card">
                <div className="hash-kicker">标本 II · early 浏览器权重</div>
                <div className="hash-file mono">assets/clock_math/early_step5000.bin</div>
                <div className="hash-short mono">{shortSha(earlyWeightsSha)}</div>
                <div className="hash-full mono">{earlyWeightsSha}</div>
                <p className="hash-desc">
                  小端序 float32 · {clockEarly.manifest.num_tensors} 张量 ·{" "}
                  {clockEarly.manifest.total_elements.toLocaleString("en-US")} 浮点数 ·{" "}
                  {formatBytes(clockEarly.manifest.byteLength)}。
                </p>
                <ShaBadge status={sha.early} />
              </article>
              <article className="hash-card">
                <div className="hash-kicker">标本 II · late 检查点 step_30000.pt</div>
                <div className="hash-file mono">checkpoints/clock_math/…/step_30000.pt</div>
                <div className="hash-short mono">{shortSha(lateCheckpointSha)}</div>
                <div className="hash-full mono">{lateCheckpointSha}</div>
                <p className="hash-desc">
                  1L×4H · {clockMeta.model.params?.toLocaleString("en-US")} 参数 · step{" "}
                  {clockLate.step}（晚 / 泛化版）。
                </p>
              </article>
              <article className="hash-card">
                <div className="hash-kicker">标本 II · late 浏览器权重</div>
                <div className="hash-file mono">assets/clock_math/late_step30000.bin</div>
                <div className="hash-short mono">{shortSha(lateWeightsSha)}</div>
                <div className="hash-full mono">{lateWeightsSha}</div>
                <p className="hash-desc">
                  小端序 float32 · {clockLate.manifest.num_tensors} 张量 ·{" "}
                  {clockLate.manifest.total_elements.toLocaleString("en-US")} 浮点数 ·{" "}
                  {formatBytes(clockLate.manifest.byteLength)}。
                </p>
                <ShaBadge status={sha.late} />
              </article>
            </div>
            <p className="verify-note">
              为什么检查点与权重哈希不同？检查点包含完整 PyTorch 封装与训练状态，权重二进制是导出脚本抽取纯权重后按行主序打包的
              float32 张量块；两者字节布局不同，但 manifest 中的 <span className="mono">source_checkpoint_sha256</span>{" "}
              将权重绑定回检查点，浏览器本地用 <span className="mono">crypto.subtle</span> 现场复核三个 .bin 文件。
            </p>
          </section>

          <section className="verify-block" aria-label="Node 跨运行时对齐">
            <h3 className="verify-h3">② Node / Vitest 跨运行时对齐误差（与浏览器实测分开标注）</h3>
            <div className="verify-alert">
              以下三组是 Node（Vitest）对 PyTorch CPU FP32 的 max |Δlogit|，仅证明跨运行时数值一致性，
              <b>不是浏览器速度或浏览器实测误差</b>。
            </div>
            <div className="verify-node-grid">
              <div className="verify-node-card">
                <span className="verify-node-label">标本 I · 原始 30 runs（parity_fixtures）</span>
                <b className="mono big-metric">max |Δlogit| = {formatSci(nodeOriginal)}</b>
                <small>
                  2.95e-6 · 硬门槛 &lt;1e-4 / 目标 &lt;1e-5 · max |Δprob|{" "}
                  {formatSci(m.parity_max_abs_diff_probs)} · max |Δattn|{" "}
                  {formatSci(m.parity_max_abs_diff_attention)}
                </small>
                <span className={`badge ${m.parity_status === "PASS" ? "ok" : "cut"}`}>
                  G2 {m.parity_status ?? "PASS"}
                </span>
              </div>
              <div className="verify-node-card">
                <span className="verify-node-label">标本 I · 扩展边界（含 headScales / 零消融）</span>
                <b className="mono big-metric">max |Δlogit| = {formatSci(memoryExt)}</b>
                <small>
                  7.61e-6 · 最坏运行 zero_L0H2 · top1 全部一致 · headScales=0 与零消融等价、1.0× 逐位一致
                </small>
                <span className="badge ok">PASS</span>
              </div>
              <div className="verify-node-card">
                <span className="verify-node-label">标本 II · 时钟脑（529 题全量）</span>
                <b className="mono big-metric">max |Δlogit| = {formatSci(clockEarlyNode)}</b>
                <small>
                  early step5000 9.82e-6 · late step30000 {formatSci(clockLateNode)} · 529 题 top1 全部一致 ·
                  零消融 4 头均 &lt;1e-5
                </small>
                <span className="badge ok">PASS</span>
              </div>
            </div>
          </section>

          <section className="verify-block" aria-label="时钟脑合法概率质量">
            <h3 className="verify-h3">③ 数学脑 0..22 合法概率质量总和（全 32 词表无 mask softmax）</h3>
            <div className="verify-legal-grid">
              <div className="verify-legal-card">
                <span className="verify-node-label">浏览器实时复算 · dev 106 有序题均值</span>
                {clockLegal && clockLegal.status === "done" ? (
                  <>
                    <b className="mono big-metric">
                      step5000 {clockLegal.early.toFixed(5)} ｜ step30000 {clockLegal.late.toFixed(5)}
                    </b>
                    <small className="mono">
                      n={clockLegal.n} 题 × 2 版本 · 浏览器实测 {formatMs(clockLegal.elapsedMs)} ms
                    </small>
                  </>
                ) : (
                  <b className="mono big-metric">浏览器实时复算中…</b>
                )}
              </div>
              <div className="verify-legal-card">
                <span className="verify-node-label">冻结记录 (model_meta.json dev)</span>
                <b className="mono big-metric">
                  step5000 {summaryLegal.early.toFixed(5)} ｜ step30000 {summaryLegal.late.toFixed(5)}
                </b>
                <small>
                  全 32 词表 softmax；Top-1 取 32 词表 argmax，落在 0..22 之外计错；合法质量 Σp[0..22] 单独记录。
                </small>
              </div>
            </div>
            <div className="verify-split-mini">
              <span>
                locked_test 封存一次性评估：组等权{" "}
                {(split.locked_test.early_step5000.group_accuracy * 100).toFixed(2)}% →{" "}
                {(split.locked_test.late_step30000.group_accuracy * 100).toFixed(2)}%（+
                {lockedGap.toFixed(2)} pp）；有序题 {split.locked_test.n_ordered} / 组{" "}
                {split.locked_test.n_groups}；合法概率质量 Σp[0..22]{" "}
                {split.locked_test.early_step5000.legal_prob_sum.toFixed(5)} →{" "}
                {split.locked_test.late_step30000.legal_prob_sum.toFixed(5)}。
              </span>
            </div>
          </section>

          <section className="verify-block" aria-label="G1 验收记录">
            <h3 className="verify-h3">④ 标本 I 验收记录（G1-v2 双头教学版 / G1-v1 历史判定）</h3>
            <div className="verify-row">
              <div className="verify-label">
                <span className="panel-kicker">G1-v1 原始单头判定</span>
                <span className="verify-sub">
                  最佳单头 {bestSingle?.head ?? "L1H3"} 平均跌幅 {bestDrop} &lt; 40 pp 门槛，如实保留为 FAIL。
                </span>
              </div>
              <span className={`badge ${g1v1Verdict === "FAIL" ? "cut" : "ok"}`}>G1-v1 {g1v1Verdict}</span>
            </div>
            <details className="clue-guard">
              <summary>含挑战线索，仍要查看？（G1-v2 双头教学版判据涉及 L1H0+L1H3）</summary>
              <div className="clue-guard-body">
                <div className="verify-row">
                  <div className="verify-label">
                    <span className="panel-kicker">G1-v2 双头教学版（L1H0+L1H3）</span>
                    <span className="verify-sub">四项判据基于隔离后的 test_ind 与 288 穷举对照。</span>
                  </div>
                  <span className={`badge ${g1v2Verdict === "PASS" ? "ok" : "cut"}`}>
                    G1-v2 {g1v2Verdict}
                  </span>
                </div>
                {criteria.length > 0 && (
                  <div className="criteria-grid">
                    {criteria.map((c, idx) => (
                      <div key={c.id ?? idx} className="criterion">
                        <span className="crit-id mono">{c.id ?? `V2-${idx + 1}`}</span>
                        <span className="crit-text">{c.criterion ?? ""}</span>
                        <span className={`crit-measured mono ${c.pass ? "ok" : "cut"}`}>
                          {c.measured ?? "—"}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </details>
          </section>

          <section className="verify-block" aria-label="当前浏览器实测读数">
            <h3 className="verify-h3">⑤ 当前浏览器实测读数（本页，非 Node 基准）</h3>
            <div className="reading-grid">
              <div className="reading">
                <span className="reading-cap">模型资源首次加载</span>
                <span className="reading-val mono">{loadMs != null ? `${formatMs(loadMs)} ms` : "—"}</span>
                <span className="reading-sub">fetch + 解码双标本权重与清单</span>
              </div>
              <div className="reading">
                <span className="reading-cap">最近一次单次前向</span>
                <span className="reading-val mono">
                  {lastForwardMs != null ? `${formatMs(lastForwardMs)} ms` : "—"}
                </span>
                <span className="reading-sub">engine.forward() 实测</span>
              </div>
              <div className="reading">
                <span className="reading-cap">最近一次点击 → 渲染帧</span>
                <span className="reading-val mono">
                  {lastClickMs != null ? `${formatMs(lastClickMs)} ms` : "—"}
                </span>
                <span className="reading-sub">按下到下一帧</span>
              </div>
              <div className="reading">
                <span className="reading-cap">最近一次时钟矩阵实测</span>
                <span className="reading-val mono">
                  {lastMatrixMs != null ? `${formatMs(lastMatrixMs)} ms` : "见挑战/自由研究页内读数"}
                </span>
                <span className="reading-sub">529 格真实前向耗时</span>
              </div>
            </div>
            <p className="verify-note">
              读数随设备、浏览器与缓存环境变化；绝不把 Node 对齐基准或 Node 耗时当作浏览器实测宣传。
            </p>
          </section>

          <section className="verify-block boundary" aria-label="科学边界声明汇总">
            <h3 className="verify-h3">⑥ 两份诚实的《科学边界声明》</h3>
            <div className="boundary-two-col">
              <div>
                <h4>标本 I · 记忆脑</h4>
                <ul>
                  {MEMORY_BOUNDARIES.map((b, i) => (
                    <li key={i}>{b}</li>
                  ))}
                </ul>
              </div>
              <div>
                <h4>标本 II · 时钟脑</h4>
                <ul>
                  {CLOCK_BOUNDARIES.map((b, i) => (
                    <li key={i}>{b}</li>
                  ))}
                </ul>
              </div>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
