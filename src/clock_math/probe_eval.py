"""
Specimen II — Clock Math probe evaluation on train/dev snapshots ONLY.

Produces:
    reports/clock_math/probe_metrics.json
    reports/clock_math/probe_summary.md

Answers:
  A-tier dev conditions (early/late snapshot pair).
  B-tier dev conditions (single-snapshot order-swap sensitivity on non-diagonal dev groups).
  4-head zero-ablation (pre-W_O z_h zeroed, b_O kept) at the best late snapshot.
  Recommended tier (A / B / C) + key curve table.

NEVER reads data/clock_math/locked_test.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import CausalTransformer, ModelConfig  # noqa: E402

VOCAB_SIZE = 32
MOD = 23
PRED_POS = 2


def load_split(path: Path) -> dict:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return {
        "rows": rows,
        "tokens": torch.tensor([r["tokens"] for r in rows], dtype=torch.int64),
        "targets": torch.tensor([r["target"] for r in rows], dtype=torch.int64),
        "groups": [tuple(r["group"]) for r in rows],
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(snapshot_path: Path):
    blob = torch.load(snapshot_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**blob["config"])
    model = CausalTransformer(cfg)
    model.load_state_dict(blob["model_state_dict"])
    model.eval()
    return model, int(blob["step"]), blob["config"]


@torch.no_grad()
def predict(model: CausalTransformer, tokens: torch.Tensor, zero_heads=None):
    logits, _, _ = model(tokens, zero_heads=zero_heads)
    pos2 = logits[:, PRED_POS, :].float()
    probs = torch.softmax(pos2, dim=-1)
    return {
        "logits": pos2,
        "probs": probs,
        "preds": probs.argmax(dim=-1),
        "legal_prob": probs[:, :MOD].sum(dim=-1),
    }


def metrics_from_outputs(out: dict, targets: torch.Tensor, groups: list[tuple[int, int]]) -> dict:
    correct = (out["preds"] == targets).to(torch.float32)
    gc: dict[tuple[int, int], list[float]] = {}
    for i, g in enumerate(groups):
        gc.setdefault(g, []).append(float(correct[i]))
    group_acc = float(sum(sum(v) / len(v) for v in gc.values()) / len(gc))
    return {
        "group_accuracy": group_acc,
        "ordered_accuracy": float(correct.mean()),
        "legal_prob_sum": float(out["legal_prob"].mean()),
        "n_correct_ordered": int(correct.sum()),
        "n_ordered": len(groups),
        "n_groups": len(gc),
    }


def eval_split(model, split, zero_heads=None) -> tuple[dict, dict]:
    out = predict(model, split["tokens"], zero_heads=zero_heads)
    m = metrics_from_outputs(out, split["targets"], split["groups"])
    return m, out


def check_A(snap_info: list[dict], train_split: dict, dev_split: dict) -> dict:
    """A-tier: exists early/late pair satisfying all four conditions."""
    candidates = []
    for early in snap_info:
        for late in snap_info:
            if late["step"] <= early["step"]:
                continue
            etr, ltr = early["train"]["group_accuracy"], late["train"]["group_accuracy"]
            edv, ldv = early["dev"]["group_accuracy"], late["dev"]["group_accuracy"]
            if etr < 0.95 or ltr < 0.95:
                continue
            if edv > 0.60 or ldv < 0.85 or (ldv - edv) < 0.25:
                continue
            # dev ordered problems wrong-early -> right-late ("早错晚对" same-direction)
            e_pred, e_tgt = early["_dev_preds"], dev_split["targets"]
            l_pred = late["_dev_preds"]
            w2r_mask = (e_pred != e_tgt) & (l_pred == e_tgt)
            n_order_w2r = int(w2r_mask.sum())
            # group-level fully-wrong-early -> fully-right-late
            dev_groups = dev_split["groups"]
            g_e: dict[tuple[int, int], list[bool]] = {}
            g_l: dict[tuple[int, int], list[bool]] = {}
            for i, g in enumerate(dev_groups):
                g_e.setdefault(g, []).append(bool(e_pred[i] == e_tgt[i]))
                g_l.setdefault(g, []).append(bool(l_pred[i] == e_tgt[i]))
            n_group_cleanflip = sum(
                1 for g in g_e if (not all(g_e[g])) and all(g_l[g])
            )
            # train problems correct in both versions
            e_trp = early["_train_preds"]
            l_trp = late["_train_preds"]
            t_tgt = train_split["targets"]
            n_train_both = int(((e_trp == t_tgt) & (l_trp == t_tgt)).sum())

            cond = {
                "train_ge_95_both": True,
                "early_dev_le_60": edv <= 0.60,
                "late_dev_ge_85": ldv >= 0.85,
                "dev_gap_ge_25pp": (ldv - edv) >= 0.25,
                "dev_wrong_to_right_ordered_ge_12": n_order_w2r >= 12,
                "train_both_correct_ge_2": n_train_both >= 2,
            }
            candidates.append(
                {
                    "early_step": early["step"],
                    "late_step": late["step"],
                    "early_train_group_acc": etr,
                    "late_train_group_acc": ltr,
                    "early_dev_group_acc": edv,
                    "late_dev_group_acc": ldv,
                    "dev_gap_pp": round((ldv - edv) * 100, 2),
                    "early_dev_legal_prob_sum": early["dev"]["legal_prob_sum"],
                    "late_dev_legal_prob_sum": late["dev"]["legal_prob_sum"],
                    "early_train_legal_prob_sum": early["train"]["legal_prob_sum"],
                    "late_train_legal_prob_sum": late["train"]["legal_prob_sum"],
                    "early_file_sha256": early["sha256"],
                    "late_file_sha256": late["sha256"],
                    "n_dev_ordered_wrong_to_right": n_order_w2r,
                    "n_dev_groups_notfullycorrect_to_fullycorrect": n_group_cleanflip,
                    "n_train_ordered_both_correct": n_train_both,
                    "conditions": cond,
                    "all_conditions_met": all(cond.values()),
                }
            )
    candidates.sort(
        key=lambda c: (
            c["all_conditions_met"],
            c["dev_gap_pp"],
            c["late_step"],
            -c["early_step"],
        ),
        reverse=True,
    )
    met = [c for c in candidates if c["all_conditions_met"]]
    return {
        "exists": len(met) > 0,
        "n_pairs_meeting_accuracy_gap": len(candidates),
        "n_pairs_all_conditions_met": len(met),
        "best_candidate": (met[0] if met else (candidates[0] if candidates else None)),
        "top_candidates": candidates[:5],
    }


def check_B(snap_info: list[dict], dev_split: dict) -> dict:
    """B-tier: single snapshot, non-diagonal dev groups, swap changes/keeps Top-1."""
    dev_groups = dev_split["groups"]
    targets = dev_split["targets"]
    results = []
    for s in snap_info:
        preds = s["_dev_preds"]
        idx_by_pair: dict[tuple[int, int], dict[tuple[int, int], int]] = {}
        for i, (a, b) in enumerate(dev_groups):
            if a == b:
                continue
            idx_by_pair.setdefault((a, b), {})[(int(dev_split["rows"][i]["tokens"][0]), int(dev_split["rows"][i]["tokens"][1]))] = i
        changed = 0
        unchanged = 0
        eligible = 0
        for (a, b), d in idx_by_pair.items():
            i_ab = d[(a, b)]
            i_ba = d[(b, a)]
            p_ab = int(preds[i_ab])
            p_ba = int(preds[i_ba])
            ok_any = (p_ab == int(targets[i_ab])) or (p_ba == int(targets[i_ba]))
            if not ok_any:
                continue
            eligible += 1
            if p_ab != p_ba:
                changed += 1
            else:
                unchanged += 1
        results.append(
            {
                "step": s["step"],
                "sha256": s["sha256"],
                "dev_group_accuracy": s["dev"]["group_accuracy"],
                "n_nondiag_groups_at_least_one_dir_correct": eligible,
                "n_changed_after_swap": changed,
                "n_unchanged_after_swap": unchanged,
                "meets_B": changed >= 6 and unchanged >= 6,
            }
        )
    meeting = [r for r in results if r["meets_B"]]
    # Prefer snapshot with highest dev accuracy among those meeting B
    meeting_sorted = sorted(meeting, key=lambda r: (r["dev_group_accuracy"], r["step"]), reverse=True)
    return {
        "exists": len(meeting) > 0,
        "n_snapshots_meeting_B": len(meeting),
        "best": meeting_sorted[0] if meeting_sorted else None,
        "per_snapshot": results,
    }


def evaluate_snapshot_list(ckpt_dir: Path, train_split: dict, dev_split: dict) -> list[dict]:
    files = sorted(ckpt_dir.glob("step_*.pt"))
    if not files:
        raise FileNotFoundError(f"no snapshots in {ckpt_dir}")
    snap_info = []
    for f in files:
        model, step, cfg = load_model(f)
        tr_m, tr_out = eval_split(model, train_split)
        dv_m, dv_out = eval_split(model, dev_split)
        snap_info.append(
            {
                "step": step,
                "file": str(f),
                "file_name": f.name,
                "sha256": sha256_file(f),
                "config": cfg,
                "train": tr_m,
                "dev": dv_m,
                "_train_preds": tr_out["preds"],
                "_dev_preds": dv_out["preds"],
                "_train_logits": tr_out["logits"],
                "_dev_logits": dv_out["logits"],
            }
        )
    snap_info.sort(key=lambda s: s["step"])
    return snap_info


def head_ablation(model, step: int, sha: str, train_split, dev_split, head_names=("L0H0", "L0H1", "L0H2", "L0H3")) -> dict:
    base_tr, tr_out = eval_split(model, train_split)
    base_dv, dv_out = eval_split(model, dev_split)
    t_tgt = train_split["targets"]
    d_tgt = dev_split["targets"]
    base_tr_err = set(torch.nonzero(tr_out["preds"] != t_tgt, as_tuple=False).flatten().tolist())
    base_dv_err = set(torch.nonzero(dv_out["preds"] != d_tgt, as_tuple=False).flatten().tolist())

    head_rows = {}
    dev_err_sets = {}
    train_err_sets = {}
    for h, name in enumerate(head_names):
        zh = {(0, h)}
        tr_m, tr_o = eval_split(model, train_split, zero_heads=zh)
        dv_m, dv_o = eval_split(model, dev_split, zero_heads=zh)
        tr_err = set(torch.nonzero(tr_o["preds"] != t_tgt, as_tuple=False).flatten().tolist())
        dv_err = set(torch.nonzero(dv_o["preds"] != d_tgt, as_tuple=False).flatten().tolist())
        dev_err_sets[name] = dv_err
        train_err_sets[name] = tr_err
        head_rows[name] = {
            "train": tr_m,
            "dev": dv_m,
            "train_group_acc_delta_pp": round((tr_m["group_accuracy"] - base_tr["group_accuracy"]) * 100, 2),
            "dev_group_acc_delta_pp": round((dv_m["group_accuracy"] - base_dv["group_accuracy"]) * 100, 2),
            "train_ordered_acc_delta_pp": round((tr_m["ordered_accuracy"] - base_tr["ordered_accuracy"]) * 100, 2),
            "dev_ordered_acc_delta_pp": round((dv_m["ordered_accuracy"] - base_dv["ordered_accuracy"]) * 100, 2),
            "dev_legal_prob_delta": round(dv_m["legal_prob_sum"] - base_dv["legal_prob_sum"], 6),
            "dev_error_set_size": len(dv_err),
            "dev_new_errors_vs_baseline": len(dv_err - base_dv_err),
            "dev_fixed_errors_vs_baseline": len(base_dv_err - dv_err),
            "train_error_set_size": len(tr_err),
            "dev_errors": sorted(dv_err),
            "train_errors": sorted(tr_err),
        }

    def pairwise_jaccard(sets: dict[str, set[int]]) -> dict:
        out = {}
        for a, b in combinations(sets.keys(), 2):
            u = sets[a] | sets[b]
            inter = sets[a] & sets[b]
            out[f"{a}_vs_{b}"] = {
                "intersection": len(inter),
                "union": len(u),
                "jaccard": round(len(inter) / len(u), 4) if u else 1.0,
            }
        return out

    dev_j = pairwise_jaccard(dev_err_sets)
    train_j = pairwise_jaccard(train_err_sets)
    dev_unique = {name: len(s - set().union(*[v for k, v in dev_err_sets.items() if k != name])) for name, s in dev_err_sets.items()}
    train_unique = {name: len(s - set().union(*[v for k, v in train_err_sets.items() if k != name])) for name, s in train_err_sets.items()}

    # Identical-signature check: two heads with exactly same error set on both splits
    sigs = {name: (tuple(sorted(dev_err_sets[name])), tuple(sorted(train_err_sets[name]))) for name in head_names}
    n_distinct_sigs = len(set(sigs.values()))

    # Heuristic distinctness: non-identical signatures and at least some unique errors or low jaccard
    jacc_vals_dev = [v["jaccard"] for v in dev_j.values()]
    jacc_vals_train = [v["jaccard"] for v in train_j.values()]
    mean_j_dev = sum(jacc_vals_dev) / len(jacc_vals_dev) if jacc_vals_dev else 1.0
    mean_j_train = sum(jacc_vals_train) / len(jacc_vals_train) if jacc_vals_train else 1.0
    distinct_patterns = n_distinct_sigs >= 2 and (
        (mean_j_dev < 0.8) or (mean_j_train < 0.8) or any(v > 0 for v in dev_unique.values()) or any(v > 0 for v in train_unique.values())
    )

    return {
        "step": step,
        "sha256": sha,
        "baseline": {"train": base_tr, "dev": base_dv},
        "heads": head_rows,
        "dev_pairwise_jaccard": dev_j,
        "train_pairwise_jaccard": train_j,
        "dev_unique_errors_per_head": dev_unique,
        "train_unique_errors_per_head": train_unique,
        "n_distinct_error_signatures": n_distinct_sigs,
        "mean_pairwise_jaccard_dev": round(mean_j_dev, 4),
        "mean_pairwise_jaccard_train": round(mean_j_train, 4),
        "distinct_error_patterns": bool(distinct_patterns),
        "free_research_4_switches_recommended": bool(distinct_patterns),
    }


def collect_run_comparison(report_root: Path, current_run: str) -> list[dict]:
    """Summarize every run's train.log (train/dev only) for the review report."""
    runs = []
    candidates = []
    # fallback runs live under reports/clock_math/runs/<name>/; primary run log at reports/clock_math/train.log
    primary_meta = report_root / "run_meta.json"
    if primary_meta.exists():
        candidates.append(("primary", report_root))
    runs_dir = report_root / "runs"
    if runs_dir.exists():
        for d in sorted(runs_dir.iterdir()):
            if d.is_dir():
                candidates.append((d.name, d))
    if report_root.name != "clock_math" and (report_root / "train.log").exists():
        # probe invoked inside a run dir
        candidates = [(report_root.name, report_root)]
    seen = set()
    for label, d in candidates:
        log_path = d / "train.log"
        if not log_path.exists():
            continue
        meta_path = d / "run_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        run_name = meta.get("run_name", label)
        if run_name in seen:
            continue
        seen.add(run_name)
        max_dev, max_dev_step, final_dev, final_train = -1.0, 0, 0.0, 0.0
        with open(log_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("#") or not line.strip():
                    continue
                p = line.rstrip("\n").split("\t")
                if len(p) < 9:
                    continue
                step = int(p[0])
                tr_acc = float(p[2])
                dv_acc = float(p[5])
                if dv_acc > max_dev:
                    max_dev, max_dev_step = dv_acc, step
                final_dev, final_train = dv_acc, tr_acc
        runs.append(
            {
                "run_name": run_name,
                "is_current": run_name == current_run,
                "lr": meta.get("lr"),
                "wd": meta.get("wd"),
                "n_layers": (meta.get("config") or {}).get("n_layers"),
                "steps": meta.get("steps"),
                "max_dev_group_acc": max_dev,
                "max_dev_step": max_dev_step,
                "final_train_group_acc": final_train,
                "final_dev_group_acc": final_dev,
            }
        )
    return runs


def fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def write_markdown(report: dict, path: Path) -> None:
    lines: list[str] = []
    L = lines.append
    L("# Specimen II — Clock Math ((a + b) mod 23) Probe Summary (train/dev ONLY)")
    L("")
    L(f"- run: `{report['run_name']}`  |  checkpoint dir: `{report['ckpt_dir']}`")
    L(f"- params: {report['params']}  |  locked_test touched: **{report['locked_test_touched']}**")
    L(f"- metric convention: all-32 softmax / Top-1 (no masking; prediction outside 0..22 = wrong); "
      f"group-equal-weight accuracy; legal prob = sum(p[0..22]).")
    L("")
    L(f"## Recommended tier: **{report['recommendation']['tier']}**")
    L("")
    L(report["recommendation"]["rationale"])
    L("")
    if report.get("run_comparison"):
        L("## Run history comparison (fallback probe configs, train/dev only)")
        L("")
        L("| run | lr | wd | layers | steps | max dev group acc | @step | final dev group acc | current report |")
        L("|---|---:|---:|---:|---:|---:|---:|---:|:---:|")
        for r in report["run_comparison"]:
            lr_s = "—" if r["lr"] is None else f"{r['lr']:g}"
            wd_s = "—" if r["wd"] is None else f"{r['wd']:g}"
            nl_s = "—" if r["n_layers"] is None else str(r["n_layers"])
            st_s = "—" if r["steps"] is None else str(r["steps"])
            L(
                f"| `{r['run_name']}` | {lr_s} | {wd_s} | {nl_s} | {st_s} | "
                f"{fmt_pct(r['max_dev_group_acc'])} | {r['max_dev_step']} | "
                f"{fmt_pct(r['final_dev_group_acc'])} | {'YES' if r['is_current'] else 'no'} |"
            )
        L("")
    L("## Key curve table (train/dev only)")
    L("")
    L("| step | train group acc | train legal prob | dev group acc | dev legal prob | dev loss | snapshot sha256 (short) |")
    L("|---:|---:|---:|---:|---:|---:|---|")
    for s in report["snapshots"]:
        L(
            f"| {s['step']} | {fmt_pct(s['train']['group_accuracy'])} | {s['train']['legal_prob_sum']:.4f} | "
            f"{fmt_pct(s['dev']['group_accuracy'])} | {s['dev']['legal_prob_sum']:.4f} | {s['dev']['loss']:.4f} | "
            f"`{s['sha256'][:16]}…` |"
        )
    L("")
    A = report["A_check"]
    L("## A-tier dev conditions")
    L("")
    L(f"- status: **{'PASS' if A['exists'] else 'FAIL'}**  "
      f"(accuracy/gap-qualified pairs = {A['n_pairs_meeting_accuracy_gap']}, all-conditions-met pairs = {A['n_pairs_all_conditions_met']})")
    best = A["best_candidate"]
    if best:
        L(f"- best candidate: early step **{best['early_step']}** / late step **{best['late_step']}**")
        L("")
        L("| item | early | late |")
        L("|---|---:|---:|")
        L(f"| step | {best['early_step']} | {best['late_step']} |")
        L(f"| snapshot sha256 | `{best['early_file_sha256']}` | `{best['late_file_sha256']}` |")
        L(f"| train group acc | {fmt_pct(best['early_train_group_acc'])} | {fmt_pct(best['late_train_group_acc'])} |")
        L(f"| dev group acc | {fmt_pct(best['early_dev_group_acc'])} | {fmt_pct(best['late_dev_group_acc'])} |")
        L(f"| dev gap | — | **{best['dev_gap_pp']} pp** |")
        L(f"| dev legal prob sum(p[0..22]) | {best['early_dev_legal_prob_sum']:.4f} | {best['late_dev_legal_prob_sum']:.4f} |")
        L(f"| train legal prob sum(p[0..22]) | {best['early_train_legal_prob_sum']:.4f} | {best['late_train_legal_prob_sum']:.4f} |")
        L("")
        L(f"- dev ordered '早错晚对' same-direction problems: **{best['n_dev_ordered_wrong_to_right']}** (threshold ≥12)")
        L(f"- dev groups not-fully-right early → fully-right late: **{best['n_dev_groups_notfullycorrect_to_fullycorrect']}**")
        L(f"- train ordered problems correct in both versions: **{best['n_train_ordered_both_correct']}** (threshold ≥2)")
        L(f"- conditions: `{json.dumps(best['conditions'])}`")
    else:
        L("- no snapshot pair met the train-acc ≥95% both / early dev ≤60% / late dev ≥85% / gap ≥25pp accuracy-gap filter.")
    L("")
    B = report["B_check"]
    L("## B-tier dev conditions (order-swap sensitivity, single snapshot)")
    L("")
    L(f"- status: **{'PASS' if B['exists'] else 'FAIL'}**  (snapshots meeting B = {B['n_snapshots_meeting_B']})")
    L("")
    L("| step | dev group acc | eligible non-diag groups | changed after swap | unchanged after swap | meets B |")
    L("|---:|---:|---:|---:|---:|:---:|")
    for r in B["per_snapshot"]:
        L(
            f"| {r['step']} | {fmt_pct(r['dev_group_accuracy'])} | {r['n_nondiag_groups_at_least_one_dir_correct']} | "
            f"{r['n_changed_after_swap']} | {r['n_unchanged_after_swap']} | {'YES' if r['meets_B'] else 'no'} |"
        )
    if B["best"]:
        L("")
        L(f"- best B snapshot: step **{B['best']['step']}** (dev group acc {fmt_pct(B['best']['dev_group_accuracy'])}), "
          f"sha256 `{B['best']['sha256']}`")
    L("")
    H = report["head_ablation"]
    L(f"## 4-head zero ablation at late candidate snapshot (step {H['step']})")
    L("")
    L(f"- snapshot sha256: `{H['sha256']}`")
    L(f"- baseline: train group acc {fmt_pct(H['baseline']['train']['group_accuracy'])}, "
      f"dev group acc {fmt_pct(H['baseline']['dev']['group_accuracy'])}")
    L("")
    L("| zeroed head | train group acc | Δ train (pp) | dev group acc | Δ dev (pp) | dev legal prob | dev errors | new dev errors | fixed dev errors |")
    L("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, row in H["heads"].items():
        L(
            f"| {name} | {fmt_pct(row['train']['group_accuracy'])} | {row['train_group_acc_delta_pp']:+.2f} | "
            f"{fmt_pct(row['dev']['group_accuracy'])} | {row['dev_group_acc_delta_pp']:+.2f} | "
            f"{row['dev']['legal_prob_sum']:.4f} | {row['dev_error_set_size']} | "
            f"{row['dev_new_errors_vs_baseline']} | {row['dev_fixed_errors_vs_baseline']} |"
        )
    L("")
    L("### Error-set pattern distinctness")
    L("")
    L(f"- distinct error signatures across 4 heads: **{H['n_distinct_error_signatures']}**")
    L(f"- mean pairwise Jaccard (dev): {H['mean_pairwise_jaccard_dev']}  |  (train): {H['mean_pairwise_jaccard_train']}")
    L(f"- dev unique-to-head errors: `{json.dumps(H['dev_unique_errors_per_head'])}`")
    L(f"- train unique-to-head errors: `{json.dumps(H['train_unique_errors_per_head'])}`")
    L(f"- distinct error patterns: **{H['distinct_error_patterns']}**  → "
      f"4-switch free research: **{'recommended' if H['free_research_4_switches_recommended'] else 'not clearly supported'}**")
    L("")
    L("Pairwise Jaccard (dev errors): `" + json.dumps(H["dev_pairwise_jaccard"]) + "`")
    L("")
    L("Pairwise Jaccard (train errors): `" + json.dumps(H["train_pairwise_jaccard"]) + "`")
    L("")

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="1L_lr1e-3_wd1.0")
    ap.add_argument("--report-dir", default=str(PROJECT_ROOT / "reports" / "clock_math"))
    ap.add_argument("--ckpt-dir", default="")
    args = ap.parse_args()

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else (PROJECT_ROOT / "checkpoints" / "clock_math" / args.run_name)

    data_dir = PROJECT_ROOT / "data" / "clock_math"
    # Only train/dev are ever loaded here. locked_test.jsonl stays sealed.
    train_split = load_split(data_dir / "train.jsonl")
    dev_split = load_split(data_dir / "dev.jsonl")

    run_meta = {}
    meta_candidates = [report_dir / "run_meta.json", report_dir / "runs" / args.run_name / "run_meta.json"]
    for mp in meta_candidates:
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            if m.get("run_name") == args.run_name:
                run_meta = m
                break
    # Locate the reports/clock_math root for cross-run comparison
    report_root = report_dir
    if report_root.parent.name == "runs":
        report_root = report_root.parent.parent
    run_comparison = collect_run_comparison(report_root, args.run_name)

    snap_info = evaluate_snapshot_list(ckpt_dir, train_split, dev_split)
    # Add losses via direct eval (needed for key curve table)
    for s in snap_info:
        model, _, _ = load_model(Path(s["file"]))
        with torch.no_grad():
            for split, key in ((train_split, "train"), (dev_split, "dev")):
                logits, _, _ = model(split["tokens"])
                pos2 = logits[:, PRED_POS, :].float()
                loss = torch.nn.functional.cross_entropy(pos2, split["targets"]).item()
                s[key]["loss"] = float(loss)

    A = check_A(snap_info, train_split, dev_split)
    B = check_B(snap_info, dev_split)

    # best late candidate for 4-head ablation
    if A["best_candidate"] is not None:
        late_step = A["best_candidate"]["late_step"]
    elif B["best"] is not None:
        late_step = B["best"]["step"]
    else:
        late_step = snap_info[-1]["step"]
    late_snap = next(s for s in snap_info if s["step"] == late_step)
    late_model, _, _ = load_model(Path(late_snap["file"]))
    H = head_ablation(late_model, late_snap["step"], late_snap["sha256"], train_split, dev_split)

    if A["exists"]:
        tier = "A"
        rationale = (
            "A-tier PASS: an early/late snapshot pair satisfies all A-tier dev conditions "
            "(train ≥95% both, early dev ≤60%, late dev ≥85%, gap ≥25pp, ≥12 dev wrong→right same-direction "
            "problems, ≥2 train problems correct in both). Recommend freezing with A-tier framing."
        )
    elif B["exists"]:
        tier = "B"
        rationale = (
            "A-tier not met; B-tier PASS: at least one snapshot has ≥6 non-diagonal dev groups whose Top-1 "
            "flips under order swap and ≥6 whose Top-1 is invariant (each with ≥1 direction correct). "
            "Recommend B-tier framing (order-commutativity probe rather than early/late generalization gap)."
        )
    else:
        tier = "C"
        rationale = (
            "Neither A-tier nor B-tier dev conditions met on the current run. Recommend further "
            "hyperparameter probing (within the 2-hour budget) before deciding the final tier."
        )
    recommendation = {
        "tier": tier,
        "rationale": rationale,
        "free_research_4_switches_recommended": H["free_research_4_switches_recommended"],
    }

    # Strip tensors before JSON dump
    def clean_snaps(snaps):
        out = []
        for s in snaps:
            d = {k: v for k, v in s.items() if not k.startswith("_")}
            out.append(d)
        return out

    report = {
        "run_name": args.run_name,
        "ckpt_dir": str(ckpt_dir),
        "params": run_meta.get("params"),
        "lr": run_meta.get("lr"),
        "wd": run_meta.get("wd"),
        "n_layers": (run_meta.get("config") or {}).get("n_layers"),
        "locked_test_touched": False,
        "run_comparison": run_comparison,
        "snapshots": clean_snaps(snap_info),
        "A_check": A,
        "B_check": B,
        "head_ablation": H,
        "recommendation": recommendation,
    }
    (report_dir / "probe_metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(report, report_dir / "probe_summary.md")
    print(f"[probe] A exists={A['exists']}  B exists={B['exists']}  -> tier {tier}")
    print(f"[probe] wrote {report_dir / 'probe_summary.md'} and probe_metrics.json")
    for s in snap_info:
        print(
            f"step {s['step']:5d}  tr_acc {s['train']['group_accuracy']*100:6.2f}%  "
            f"dv_acc {s['dev']['group_accuracy']*100:6.2f}%  dv_legal {s['dev']['legal_prob_sum']:.4f}"
        )


if __name__ == "__main__":
    main()
