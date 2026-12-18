"""
Specimen II — pre-locked-test freeze manifest registry.

Writes reports/clock_math/freeze_manifest.json BEFORE any script parses or
evaluates data/clock_math/locked_test.jsonl.  Only train/dev are used to
enumerate the selection pools and record snapshot provenance / preset A-tier
locked-test thresholds.

locked_test.jsonl is hashed as raw bytes for provenance only; its rows are
never parsed or scored here.
"""

from __future__ import annotations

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

RUN_NAME = "1L_lr2e-3_wd1.0"
CKPT_DIR_REL = f"checkpoints/clock_math/{RUN_NAME}"
EARLY_FILE = "step_05000.pt"
LATE_FILE = "step_30000.pt"
DATA_DIR = PROJECT_ROOT / "data" / "clock_math"
REPORT_DIR = PROJECT_ROOT / "reports" / "clock_math"
MOD = 23


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _group_stats(rows: list[dict], preds: torch.Tensor, targets: torch.Tensor) -> dict:
    out: dict[tuple[int, int], dict] = {}
    for i, r in enumerate(rows):
        g = tuple(r["group"])
        out.setdefault(g, []).append(
            {
                "tokens": r["tokens"],
                "direction": r["direction"],
                "target": int(targets[i]),
                "pred": int(preds[i]),
                "correct": bool(int(preds[i]) == int(targets[i])),
            }
        )
    return out


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    train_split = load_split(DATA_DIR / "train.jsonl")
    dev_split = load_split(DATA_DIR / "dev.jsonl")

    early_path = PROJECT_ROOT / CKPT_DIR_REL / EARLY_FILE
    late_path = PROJECT_ROOT / CKPT_DIR_REL / LATE_FILE
    early_model, early_step, early_cfg = load_model(early_path)
    late_model, late_step, late_cfg = load_model(late_path)
    assert early_step == 5000, early_step
    assert late_step == 30000, late_step
    assert early_cfg == late_cfg

    early_dev_out = predict(early_model, dev_split["tokens"])
    late_dev_out = predict(late_model, dev_split["tokens"])
    early_train_out = predict(early_model, train_split["tokens"])
    late_train_out = predict(late_model, train_split["tokens"])

    early_dev_m = metrics_from_outputs(early_dev_out, dev_split["targets"], dev_split["groups"])
    late_dev_m = metrics_from_outputs(late_dev_out, dev_split["targets"], dev_split["groups"])
    early_train_m = metrics_from_outputs(early_train_out, train_split["targets"], train_split["groups"])
    late_train_m = metrics_from_outputs(late_train_out, train_split["targets"], train_split["groups"])

    # ---- Dev pools ----
    e_dev = early_dev_out["preds"]
    l_dev = late_dev_out["preds"]
    d_tgt = dev_split["targets"]
    d_rows = dev_split["rows"]

    dev_groups: dict[tuple[int, int], list[int]] = {}
    for i, r in enumerate(d_rows):
        dev_groups.setdefault(tuple(r["group"]), []).append(i)

    w2r_groups = []
    both_correct_groups = []
    both_correct_ordered = []
    for g in sorted(dev_groups):
        idxs = dev_groups[g]
        per_dir = []
        has_w2r = False
        all_both = True
        for i in idxs:
            e_ok = bool(int(e_dev[i]) == int(d_tgt[i]))
            l_ok = bool(int(l_dev[i]) == int(d_tgt[i]))
            if (not e_ok) and l_ok:
                has_w2r = True
            if e_ok and l_ok:
                both_correct_ordered.append(
                    {
                        "tokens": d_rows[i]["tokens"],
                        "group": list(g),
                        "direction": d_rows[i]["direction"],
                        "target": int(d_tgt[i]),
                        "early_pred": int(e_dev[i]),
                        "late_pred": int(l_dev[i]),
                    }
                )
            else:
                all_both = False
            per_dir.append(
                {
                    "tokens": d_rows[i]["tokens"],
                    "direction": d_rows[i]["direction"],
                    "target": int(d_tgt[i]),
                    "early_pred": int(e_dev[i]),
                    "late_pred": int(l_dev[i]),
                    "early_correct": e_ok,
                    "late_correct": l_ok,
                    "wrong_to_right_same_direction": (not e_ok) and l_ok,
                }
            )
        if has_w2r:
            w2r_groups.append(
                {
                    "group": list(g),
                    "n_wrong_to_right_directions": sum(1 for d in per_dir if d["wrong_to_right_same_direction"]),
                    "n_ordered_directions": len(idxs),
                    "directions": per_dir,
                }
            )
        if all_both:
            both_correct_groups.append(
                {"group": list(g), "directions": per_dir}
            )

    # ---- Train pool ----
    e_tr = early_train_out["preds"]
    l_tr = late_train_out["preds"]
    t_tgt = train_split["targets"]
    train_both_correct = []
    for i, r in enumerate(train_split["rows"]):
        if int(e_tr[i]) == int(t_tgt[i]) and int(l_tr[i]) == int(t_tgt[i]):
            train_both_correct.append(
                {
                    "tokens": r["tokens"],
                    "group": list(r["group"]),
                    "direction": r["direction"],
                    "target": int(t_tgt[i]),
                    "early_pred": int(e_tr[i]),
                    "late_pred": int(l_tr[i]),
                }
            )

    assert len(w2r_groups) >= 12, f"dev wrong->right groups = {len(w2r_groups)} < 12"
    assert len(train_both_correct) >= 2, f"train both-correct = {len(train_both_correct)} < 2"

    data_meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))
    train_sha = sha256_file(DATA_DIR / "train.jsonl")
    dev_sha = sha256_file(DATA_DIR / "dev.jsonl")
    locked_sha = sha256_file(DATA_DIR / "locked_test.jsonl")
    assert train_sha == data_meta["files"]["train.jsonl"]
    assert dev_sha == data_meta["files"]["dev.jsonl"]
    assert locked_sha == data_meta["locked_test_sha256"]

    manifest = {
        "schema_version": 1,
        "specimen": "II_clock_math_mod23",
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "FROZEN_BEFORE_LOCKED_TEST_EVALUATION",
        "freeze_policy": (
            "Only the two registered snapshots below may be evaluated on locked_test, "
            "once. No checkpoint/snapshot switching or retraining after viewing locked_test results."
        ),
        "training_run": {
            "run_name": RUN_NAME,
            "architecture": {
                "n_layers": 1,
                "n_heads": 4,
                "d_model": 64,
                "d_ff": 128,
                "vocab_size": 32,
                "max_seq_len": 8,
                "ln_eps": 1e-5,
                "params": int(early_model.count_params()),
                "source_script": "src/clock_math/train.py",
                "reused_model": "src/model.py::CausalTransformer",
            },
            "task": "input tokens [a, b, 23] at T=3; read logits at pos=2; target y=(a+b)%23",
            "metric_conventions": {
                "softmax_vocab": "all 32 vocab entries, NO masking",
                "top1": "argmax over all 32 entries; prediction outside 0..22 counts as wrong",
                "legal_prob": "sum(p[0..22]) recorded separately",
                "group_accuracy": "group-equal-weight: mean over unordered groups of mean direction accuracy (diagonal counted once)",
                "ordered_accuracy": "mean over ordered problems",
            },
            "optimizer": "AdamW(lr=2e-3, betas=(0.9,0.98), weight_decay=1.0), full-batch 319 ordered train problems, constant LR",
            "train_seed": 1337,
            "data_seed": 2026,
            "steps": 40000,
        },
        "locked_checkpoints": {
            "early": {
                "role": "early_memorized",
                "step": 5000,
                "path": f"{CKPT_DIR_REL}/{EARLY_FILE}",
                "sha256": sha256_file(early_path),
                "n_bytes": early_path.stat().st_size,
            },
            "late": {
                "role": "late_generalized",
                "step": 30000,
                "path": f"{CKPT_DIR_REL}/{LATE_FILE}",
                "sha256": sha256_file(late_path),
                "n_bytes": late_path.stat().st_size,
            },
        },
        "data_splits": {
            "train": {
                "file": "data/clock_math/train.jsonl",
                "sha256": train_sha,
                "n_groups": 166,
                "n_ordered": 319,
            },
            "dev": {
                "file": "data/clock_math/dev.jsonl",
                "sha256": dev_sha,
                "n_groups": 55,
                "n_ordered": 106,
            },
            "locked_test": {
                "file": "data/clock_math/locked_test.jsonl",
                "sha256": locked_sha,
                "n_groups": 55,
                "n_ordered": 104,
                "sealed_until_now": True,
            },
            "split_audit": {
                "unordered_group_intersections": data_meta["audit"]["unordered_group_intersections"],
                "ordered_problem_intersections": data_meta["audit"]["ordered_problem_intersections"],
                "same_split_violations": data_meta["audit"]["same_split_violations"],
                "total_ordered_problems": data_meta["audit"]["total_ordered_problems"],
            },
        },
        "train_dev_reference_metrics": {
            "early_step5000": {"train": early_train_m, "dev": early_dev_m},
            "late_step30000": {"train": late_train_m, "dev": late_dev_m},
        },
        "dev_selection_pools": {
            "swap_wrong_to_right_same_direction_groups": {
                "criterion": "unordered dev group with >=1 ordered direction wrong at step5000 and right at step30000",
                "n_groups": len(w2r_groups),
                "threshold_min_groups": 12,
                "passes_threshold": len(w2r_groups) >= 12,
                "groups": w2r_groups,
            },
            "dev_both_versions_correct_groups": {
                "criterion": "dev unordered groups whose every ordered direction is correct at both step5000 and step30000 (unseen during training)",
                "n_groups": len(both_correct_groups),
                "groups": both_correct_groups,
            },
            "dev_both_versions_correct_ordered_problems": {
                "criterion": "ordered dev problems correct at both step5000 and step30000 (unseen during training)",
                "n_ordered": len(both_correct_ordered),
                "problems": both_correct_ordered,
            },
        },
        "train_selection_pools": {
            "train_both_versions_correct_practice_problems": {
                "criterion": "ordered train problems correct at both step5000 and step30000",
                "n_ordered": len(train_both_correct),
                "threshold_min_problems": 2,
                "passes_threshold": len(train_both_correct) >= 2,
                "problems": train_both_correct,
            }
        },
        "preset_a_tier_locked_test_thresholds": {
            "late_group_equal_weight_accuracy_min": 0.80,
            "late_minus_early_group_accuracy_min_pp": 20.0,
            "rule": "(late group acc >= 0.80) AND ((late - early) group acc >= 0.20)",
            "locked_test_evaluated_yet": False,
        },
    }

    out_path = REPORT_DIR / "freeze_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[freeze] registered -> {out_path}")
    print(f"[freeze] early step 5000  sha256={manifest['locked_checkpoints']['early']['sha256']}")
    print(f"[freeze] late  step 30000 sha256={manifest['locked_checkpoints']['late']['sha256']}")
    print(f"[freeze] train/dev/locked_test sha256 = {train_sha[:12]}... / {dev_sha[:12]}... / {locked_sha[:12]}...")
    print(f"[freeze] dev train/dev ref: step5000 dev={early_dev_m['group_accuracy']*100:.2f}% "
          f"step30000 dev={late_dev_m['group_accuracy']*100:.2f}%")
    print(f"[freeze] dev wrong->right same-direction groups = {len(w2r_groups)} (threshold >=12)")
    print(f"[freeze] dev both-versions-correct groups = {len(both_correct_groups)}, ordered = {len(both_correct_ordered)}")
    print(f"[freeze] train both-versions-correct practice problems = {len(train_both_correct)} (threshold >=2)")
    print("[freeze] locked_test rows NOT parsed/evaluated in this step")


if __name__ == "__main__":
    main()
