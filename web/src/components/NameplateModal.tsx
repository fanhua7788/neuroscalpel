import { useEffect, useRef, useState } from "react";

import type { ModelMetaLike, WeightsManifest } from "../engine";
import { formatBytes, formatMs } from "../lib/analysis";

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
    explanation?: string;
    details?: { best_single_head?: { head?: string; ind_mean_signed_drop_pp?: number } };
  };
}

interface MetaView extends ModelMetaLike {
  checkpoint_sha256?: string;
  parity_max_abs_diff?: number;
  parity_max_abs_diff_probs?: number;
  parity_max_abs_diff_attention?: number;
  parity_target_1e5_pass?: boolean;
  parity_status?: string;
  g1?: G1Meta;
  model: ModelMetaLike["model"] & { params?: number; name?: string };
}

interface NameplateModalProps {
  manifest: WeightsManifest;
  meta: ModelMetaLike;
  weightsBuffer: ArrayBuffer;
  loadMs: number | null;
  lastForwardMs: number | null;
  lastClickMs: number | null;
  onClose: () => void;
}

type ShaStatus = "pending" | "match" | "mismatch" | "unavailable";

function shortSha(sha: string): string {
  return sha.length > 12 ? `${sha.slice(0, 12)}…` : sha;
}

function formatSci(v: number | undefined): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  return v.toExponential(2);
}

export function NameplateModal({
  manifest,
  meta,
  weightsBuffer,
  loadMs,
  lastForwardMs,
  lastClickMs,
  onClose,
}: NameplateModalProps) {
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const [shaStatus, setShaStatus] = useState<ShaStatus>("pending");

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
    const subtle = typeof crypto !== "undefined" ? crypto.subtle : undefined;
    if (!subtle) {
      setShaStatus("unavailable");
      return;
    }
    subtle
      .digest("SHA-256", weightsBuffer)
      .then((digest) => {
        if (cancelled) return;
        const hex = Array.from(new Uint8Array(digest))
          .map((b) => b.toString(16).padStart(2, "0"))
          .join("");
        setShaStatus(hex === manifest.sha256 ? "match" : "mismatch");
      })
      .catch(() => {
        if (!cancelled) setShaStatus("unavailable");
      });
    return () => {
      cancelled = true;
    };
  }, [weightsBuffer, manifest.sha256]);

  const m = meta as MetaView;
  const checkpointSha = manifest.source_checkpoint_sha256 ?? m.checkpoint_sha256 ?? "—";
  const weightsSha = manifest.sha256;
  const g1 = m.g1;
  const g1v2Verdict = g1?.g1_v2?.verdict ?? g1?.current_verdict ?? "—";
  const g1v1Verdict = g1?.g1_v1_original_single_head?.verdict ?? "—";
  const criteria = g1?.g1_v2?.criteria ?? [];
  const bestSingle = g1?.g1_v1_original_single_head?.details?.best_single_head;
  const bestHead = bestSingle?.head ?? "L1H3";
  const bestDrop =
    typeof bestSingle?.ind_mean_signed_drop_pp === "number"
      ? `${bestSingle.ind_mean_signed_drop_pp.toFixed(2)} pp`
      : "35.89 pp";
  const parityPass = m.parity_status === "PASS" || m.parity_target_1e5_pass === true;

  const shaStatusText: Record<ShaStatus, string> = {
    pending: "浏览器 SHA-256 复核中…",
    match: "浏览器 SHA-256 复核：一致（crypto.subtle）",
    mismatch: "浏览器 SHA-256 复核：不一致（请检查部署资产）",
    unavailable: "当前环境不支持 crypto.subtle，未做浏览器复核",
  };

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        className="modal-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="nameplate-title"
      >
        <div className="modal-head">
          <div>
            <div className="modal-kicker">RESEARCH VERIFICATION · 科研验真</div>
            <h2 id="nameplate-title">科研验真 · 双哈希仪器铭牌</h2>
          </div>
          <button
            type="button"
            ref={closeBtnRef}
            className="modal-close"
            onClick={onClose}
            aria-label="关闭铭牌"
          >
            ×
          </button>
        </div>

        <div className="modal-body">
          <section className="hash-grid" aria-label="双哈希标识">
            <article className="hash-card checkpoint">
              <div className="hash-kicker">① 训练检查点</div>
              <div className="hash-file mono">checkpoints/model.pt</div>
              <div className="hash-short mono">{shortSha(checkpointSha)}</div>
              <div className="hash-full mono">{checkpointSha}</div>
              <p className="hash-desc">
                PyTorch 训练产物（完整检查点序列化）。{m.model.n_layers}L×{m.model.n_heads}H ·
                d_model={m.model.d_model} · {typeof m.model.params === "number"
                  ? m.model.params.toLocaleString("en-US")
                  : "73,504"}{" "}
                参数 · seed={m.seed ?? 1337} · {m.steps ?? 60000} steps（阶段一锁定，未重训）。
              </p>
            </article>

            <article className="hash-card weights">
              <div className="hash-kicker">② 浏览器权重</div>
              <div className="hash-file mono">assets/weights.bin</div>
              <div className="hash-short mono">{shortSha(weightsSha)}</div>
              <div className="hash-full mono">{weightsSha}</div>
              <p className="hash-desc">
                从 model.pt 抽取的纯权重紧凑二进制：小端序 float32 · {manifest.num_tensors} 个张量 ·{" "}
                {manifest.total_elements.toLocaleString("en-US")} 个浮点数 ·{" "}
                {formatBytes(manifest.byteLength)}。
              </p>
              <div className={`sha-check ${shaStatus}`}>{shaStatusText[shaStatus]}</div>
            </article>
          </section>

          <div className="hash-explain">
            <b>为什么两个 SHA-256 不同？</b>{" "}
            model.pt 是 PyTorch 检查点（包含完整封装与训练状态），weights.bin 是导出脚本从中抽取纯权重后按行主序打包的
            float32 张量块。字节布局不同 → 哈希不同；<span className="mono">manifest.json</span> 中的{" "}
            <span className="mono">source_checkpoint_sha256</span> 把 weights.bin 绑定回模型检查点，浏览器本地再以{" "}
            <span className="mono">crypto.subtle</span> 现场复核 weights.bin 哈希。
          </div>

          <section className="verify-section" aria-label="对齐与验收记录">
            <div className="verify-row">
              <div className="verify-label">
                <span className="panel-kicker">Node 跨运行时对齐（PyTorch CPU FP32 ↔ pure-TS）</span>
                <span className="verify-sub">
                  max |Δprob| {formatSci(m.parity_max_abs_diff_probs)} · max |Δattn|{" "}
                  {formatSci(m.parity_max_abs_diff_attention)} · 硬门槛 &lt;1e-4 / 目标 &lt;1e-5
                </span>
              </div>
              <div className="verify-value">
                <span className="mono big-metric">max |Δlogit| = {formatSci(m.parity_max_abs_diff)}</span>
                <span className={`badge ${parityPass ? "ok" : "cut"}`}>
                  {parityPass ? "G2 PASS" : "G2 待复核"}
                </span>
              </div>
            </div>

            <div className="verify-row">
              <div className="verify-label">
                <span className="panel-kicker">G1-v2 双头教学版（L1H0+L1H3）</span>
                <span className="verify-sub">
                  当前验收口径；四项判据基于隔离后的 test_ind 与 288 穷举对照。
                </span>
              </div>
              <div className="verify-value">
                <span className={`badge ${g1v2Verdict === "PASS" ? "ok" : "cut"}`}>
                  G1-v2 {g1v2Verdict}
                </span>
              </div>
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

            <div className="verify-row">
              <div className="verify-label">
                <span className="panel-kicker">历史 G1-v1 原始单头判定</span>
                <span className="verify-sub">
                  如实保留：最佳单头 {bestHead} 平均跌幅 {bestDrop} &lt; 40 pp 门槛，未找到反直觉头；归纳相关信号分布在
                  L1H0+L1H3 两个头上，因此不以单头口径改写历史结论。
                </span>
              </div>
              <div className="verify-value">
                <span className={`badge ${g1v1Verdict === "FAIL" ? "cut" : "ok"}`}>
                  G1-v1 {g1v1Verdict}
                </span>
              </div>
            </div>
          </section>

          <section className="boundary" aria-label="科学边界声明">
            <h3>《科学边界声明》</h3>
            <ul>
              <li>
                本仪器仅展示一个 73,504 参数的 2 层 4 头极小型 Decoder-only Transformer，在 32 词表、单一 32
                环局部规则 + 长程复制的合成数据上训练；结论限定于本合成任务，不声称发现通用大模型机制。
              </li>
              <li>
                训练 / 开发 / 测试严格隔离；首屏样例 dev_086_2 属于 dev 集（仅用于病例选择），不构成未见测试集证据。288
                条 32-环序列是已知局部规则的穷举对照（288 已知局部规则穷举），不是未见验证集。
              </li>
              <li>
                因果干预口径固定为：z_h 在 W_O 之前的零消融（保留 b_O）与 pred_pos 单点激活移植；Top-5、排名与注意力均为浏览器本地推理
                pure-TS 引擎实时计算，不使用 cases.json 预填数值。
              </li>
              <li>
                Node 对齐误差用于证明跨运行时数值一致性，不代表浏览器速度；下方浏览器实测读数随设备、浏览器与缓存环境变化，不把
                Node 基准耗时当作浏览器耗时宣传。
              </li>
            </ul>
          </section>

          <section className="live-readings" aria-label="当前浏览器实测读数">
            <div className="live-head">
              <span className="panel-kicker">当前浏览器实测读数（本页）</span>
              <span className="live-tag">非 Node 基准 · 随设备刷新</span>
            </div>
            <div className="reading-grid">
              <div className="reading">
                <span className="reading-cap">权重首次加载</span>
                <span className="reading-val mono">
                  {loadMs != null ? `${formatMs(loadMs)} ms` : "—"}
                </span>
                <span className="reading-sub">fetch + 解码 weights.bin 与清单</span>
              </div>
              <div className="reading">
                <span className="reading-cap">最近一次单次前向</span>
                <span className="reading-val mono">
                  {lastForwardMs != null ? `${formatMs(lastForwardMs)} ms` : "—"}
                </span>
                <span className="reading-sub">最近一次 engine.forward() 实测</span>
              </div>
              <div className="reading">
                <span className="reading-cap">按钮点击 → 界面更新</span>
                <span className="reading-val mono">
                  {lastClickMs != null ? `${formatMs(lastClickMs)} ms` : "—"}
                </span>
                <span className="reading-sub">点击按下到下一渲染帧</span>
              </div>
            </div>
            <p className="live-note">
              读数在页面内自动记录：关闭铭牌后点击任意实验按钮，再次打开即可刷新「单次前向」与「点击 → 更新」。
            </p>
          </section>
        </div>
      </div>
    </div>
  );
}
