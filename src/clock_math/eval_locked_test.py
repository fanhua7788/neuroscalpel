"""
Specimen II — ONE-TIME sealed evaluation on data/clock_math/locked_test.jsonl.

Preconditions enforced here:
  * reports/clock_math/freeze_manifest.json exists and carries the SHA-256 of
    both frozen checkpoints and all three split files.
  * Only the two registered snapshots (early step 5000, late step 30000) are
    loaded; hashes are re-verified before any forward pass.
  * No snapshot selection / retraining logic: the verdict uses the preset
    A-tier threshold recorded in the manifest BEFORE locked_test was read.

Writes:
  reports/clock_math/locked_test_report.json
  reports/clock_math/locked_test_report.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clock_math.probe_eval import (  # noqa: E402
    load_model,
    load_split,
    metrics_from_outputs,
    predict,
)

DATA_DIR = PROJECT_ROOT / "data" / "clock_math"
REPORT_DIR = PROJECT_ROOT / "reports" / "clock_math"
MANIFEST_PATH = REPORT_DIR / "freeze_manifest.json"
MOD = 23
HEADS = ["L0H0", "L0H1", "L0H2", "L0H3"]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def full_metrics(out: dict, split: dict) -> dict:
    m = metrics_from_outputs(out, split["targets"], split["groups"])
    preds = out["preds"]
    m["n_pred_outside_0_22"] = int(((preds < 0) | (preds > MOD - 1)).sum())
    m["n_ordered_correct"] = int((preds == split["targets"]).sum())
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-write existing sealed report (hash checks still enforced)")
    args = ap.parse_args()

    out_json = REPORT_DIR / "locked_test_report.json"
    out_md = REPORT_DIR / "locked_test_report.md"
    if out_json.exists() and not args.force:
        raise SystemExit(
            f"refusing to re-run one-time sealed evaluation: {out_json} already exists "
            "(pass --force only to regenerate the archived report from the same frozen manifest)"
        )
    if not MANIFEST_PATH.exists():
        raise SystemExit(f"missing freeze manifest: {MANIFEST_PATH}; run freeze_manifest.py first")

    torch.set_num_threads(1)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("preset_a_tier_locked_test_thresholds", {}).get("locked_test_evaluated_yet"):
        # informative only; the manifest is immutable audit evidence
        print("[warn] manifest already flagged locked_test_evaluated_yet=True")

    # ---- Verify frozen provenance ----
    def verify(rel_path: str, expected_sha: str) -> Path:
        p = PROJECT_ROOT / rel_path
        if not p.exists():
            raise SystemExit(f"missing frozen file: {p}")
        actual = sha256_file(p)
        if actual != expected_sha:
            raise SystemExit(f"SHA-256 mismatch for {rel_path}: expected {expected_sha}, got {actual}")
        return p

    early_info = manifest["locked_checkpoints"]["early"]
    late_info = manifest["locked_checkpoints"]["late"]
    early_path = verify(early_info["path"], early_info["sha256"])
    late_path = verify(late_info["path"], late_info["sha256"])
    for split_name in ("train", "dev", "locked_test"):
        info = manifest["data_splits"][split_name]
        verify(info["file"], info["sha256"])

    assert int(early_info["step"]) == 5000 and int(late_info["step"]) == 30000

    # ---- Load locked_test (first and only evaluation) ----
    locked_split = load_split(DATA_DIR / "locked_test.jsonl")
    assert len(locked_split["rows"]) == 104, len(locked_split["rows"])
    assert len(set(locked_split["groups"])) == 55, len(set(locked_split["groups"]))

    early_model, early_step, _ = load_model(early_path)
    late_model, late_step, _ = load_model(late_path)
    assert early_step == 5000 and late_step == 30000

    early_out = predict(early_model, locked_split["tokens"])
    late_out = predict(late_model, locked_split["tokens"])

    early_m = full_metrics(early_out, locked_split)
    late_m = full_metrics(late_out, locked_split)

    gap_pp = round((late_m["group_accuracy"] - early_m["group_accuracy"]) * 100.0, 4)
    ordered_gap_pp = round((late_m["ordered_accuracy"] - early_m["ordered_accuracy"]) * 100.0, 4)
    legal_gap = round(late_m["legal_prob_sum"] - early_m["legal_prob_sum"], 6)

    thr = manifest["preset_a_tier_locked_test_thresholds"]
    late_min = float(thr["late_group_equal_weight_accuracy_min"])
    gap_min = float(thr["late_minus_early_group_accuracy_min_pp"])
    cond_late = late_m["group_accuracy"] >= late_min
    cond_gap = gap_pp >= gap_min
    verdict = "PASS" if (cond_late and cond_gap) else "FAIL"

    # ---- Archival observation: step 30000 4 single-head ablations on locked_test ----
    ablation_rows = {}
    for h, name in enumerate(HEADS):
        zh = {(0, h)}
        abl_out = predict(late_model, locked_split["tokens"], zero_heads=zh)
        abl_m = full_metrics(abl_out, locked_split)
        ablation_rows[name] = {
            "group_accuracy": abl_m["group_accuracy"],
            "ordered_accuracy": abl_m["ordered_accuracy"],
            "legal_prob_sum": abl_m["legal_prob_sum"],
            "group_acc_delta_pp": round((abl_m["group_accuracy"] - late_m["group_accuracy"]) * 100.0, 4),
            "ordered_acc_delta_pp": round((abl_m["ordered_accuracy"] - late_m["ordered_accuracy"]) * 100.0, 4),
            "legal_prob_delta": round(abl_m["legal_prob_sum"] - late_m["legal_prob_sum"], 6),
            "n_ordered_correct": abl_m["n_ordered_correct"],
            "n_ordered": abl_m["n_ordered"],
        }

    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sealed_one_time": True,
        "freeze_manifest": "reports/clock_math/freeze_manifest.json",
        "freeze_manifest_sha256": sha256_file(MANIFEST_PATH),
        "run_name": manifest["training_run"]["run_name"],
        "metric_conventions": manifest["training_run"]["metric_conventions"],
        "locked_test": {
            "file": "data/clock_math/locked_test.jsonl",
            "sha256": manifest["data_splits"]["locked_test"]["sha256"],
            "n_groups": 55,
            "n_ordered": 104,
        },
        "snapshots": {
            "early_step5000": {
                "path": early_info["path"],
                "checkpoint_sha256": early_info["sha256"],
                "step": 5000,
                "group_accuracy": early_m["group_accuracy"],
                "ordered_accuracy": early_m["ordered_accuracy"],
                "legal_prob_sum": early_m["legal_prob_sum"],
                "n_ordered_correct": early_m["n_ordered_correct"],
                "n_ordered": early_m["n_ordered"],
                "n_groups": early_m["n_groups"],
                "n_pred_outside_0_22": early_m["n_pred_outside_0_22"],
            },
            "late_step30000": {
                "path": late_info["path"],
                "checkpoint_sha256": late_info["sha256"],
                "step": 30000,
                "group_accuracy": late_m["group_accuracy"],
                "ordered_accuracy": late_m["ordered_accuracy"],
                "legal_prob_sum": late_m["legal_prob_sum"],
                "n_ordered_correct": late_m["n_ordered_correct"],
                "n_ordered": late_m["n_ordered"],
                "n_groups": late_m["n_groups"],
                "n_pred_outside_0_22": late_m["n_pred_outside_0_22"],
            },
        },
        "early_vs_late": {
            "group_accuracy_gap_pp": gap_pp,
            "ordered_accuracy_gap_pp": ordered_gap_pp,
            "legal_prob_sum_gap": legal_gap,
        },
        "preset_a_tier_thresholds": {
            "late_group_equal_weight_accuracy_min": late_min,
            "late_minus_early_group_accuracy_min_pp": gap_min,
            "late_ge_min": bool(cond_late),
            "gap_ge_min": bool(cond_gap),
            "verdict": verdict,
        },
        "a_tier_final_verdict": verdict,
        "step30000_single_head_ablation_observation": ablation_rows,
        "policy_note": (
            "Single-head ablations are archived observation only; no model/snapshot "
            "reselection is performed after reading locked_test."
        ),
        "locked_test_evaluated": True,
    }

    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    def pct(x: float) -> str:
        return f"{x * 100:.2f}%"

    lines = []
    L = lines.append
    L("# Specimen II — Clock Math ((a + b) mod 23) One-Time Sealed Locked-Test Report")
    L("")
    L(f"- generated_at_utc: `{report['generated_at_utc']}`")
    L(f"- freeze manifest: `{report['freeze_manifest']}` (sha256 `{report['freeze_manifest_sha256']}`)")
    L(f"- locked_test: `data/clock_math/locked_test.jsonl` sha256 `{report['locked_test']['sha256']}` "
      f"({report['locked_test']['n_groups']} groups / {report['locked_test']['n_ordered']} ordered)")
    L("- metric convention: all-32 softmax/Top-1 (no mask; outside 0..22 = wrong); group-equal-weight accuracy; "
      "legal prob = sum(p[0..22]).")
    L("")
    L(f"## A-tier final locked-test verdict: **{verdict}**")
    L("")
    L(f"- preset thresholds (recorded before evaluation): late group acc ≥ {late_min*100:.0f}% AND "
      f"late − early ≥ {gap_min:.0f} pp")
    L(f"- late check: {pct(late_m['group_accuracy'])} ≥ {late_min*100:.0f}% → "
      f"**{'PASS' if cond_late else 'FAIL'}**")
    L(f"- gap check: {gap_pp:+.2f} pp ≥ {gap_min:.0f} pp → **{'PASS' if cond_gap else 'FAIL'}**")
    L("")
    L("## Registered snapshots on locked_test")
    L("")
    L("| snapshot | step | checkpoint sha256 | group-equal acc | ordered acc | legal prob sum(p[0..22]) | ordered correct |")
    L("|---|---:|---|---:|---:|---:|---:|")
    for key, label in (("early_step5000", "early"), ("late_step30000", "late")):
        s = report["snapshots"][key]
        L(
            f"| {label} | {s['step']} | `{s['checkpoint_sha256']}` | {pct(s['group_accuracy'])} | "
            f"{pct(s['ordered_accuracy'])} | {s['legal_prob_sum']:.6f} | "
            f"{s['n_ordered_correct']}/{s['n_ordered']} |"
        )
    L("")
    L(f"- late − early group acc gap: **{gap_pp:+.2f} pp**")
    L(f"- late − early ordered acc gap: **{ordered_gap_pp:+.2f} pp**")
    L(f"- late − early legal prob sum gap: {legal_gap:+.6f}")
    L("")
    L("## Archival observation — step 30000 single-head zero ablation on locked_test")
    L("")
    L("> Observation only; no model selection or snapshot change follows from this table.")
    L("")
    L("| zeroed head | group-equal acc | Δ group (pp) | ordered acc | Δ ordered (pp) | legal prob sum(p[0..22]) |")
    L("|---|---:|---:|---:|---:|---:|")
    for name, row in ablation_rows.items():
        L(
            f"| {name} | {pct(row['group_accuracy'])} | {row['group_acc_delta_pp']:+.2f} | "
            f"{pct(row['ordered_accuracy'])} | {row['ordered_acc_delta_pp']:+.2f} | "
            f"{row['legal_prob_sum']:.6f} |"
        )
    L("")
    out_md.write_text("\n".join(lines), encoding="utf-8")

    print(f"[locked_test] one-time sealed evaluation complete -> {out_json}")
    print(f"[locked_test] early step5000:  group={early_m['group_accuracy']*100:.2f}%  "
          f"ordered={early_m['ordered_accuracy']*100:.2f}%  legal_prob={early_m['legal_prob_sum']:.6f}")
    print(f"[locked_test] late  step30000: group={late_m['group_accuracy']*100:.2f}%  "
          f"ordered={late_m['ordered_accuracy']*100:.2f}%  legal_prob={late_m['legal_prob_sum']:.6f}")
    print(f"[locked_test] gap = {gap_pp:+.2f} pp  | A-tier verdict = {verdict}")
    for name, row in ablation_rows.items():
        print(f"[locked_test] zero {name}: group={row['group_accuracy']*100:.2f}% "
              f"({row['group_acc_delta_pp']:+.2f} pp)  ordered={row['ordered_accuracy']*100:.2f}%  "
              f"legal_prob={row['legal_prob_sum']:.6f}")


if __name__ == "__main__":
    main()
