"""
Specimen II — export frozen Clock Math checkpoints to isolated static web assets.

Writes ONLY under web/public/assets/clock_math/ (never touches the memory-brain
assets at web/public/assets/*):

  early_step5000.bin       little-endian float32 packed parameters (step 5000)
  early_manifest.json      tensor table + source_checkpoint_sha256 + weights_sha256
  late_step30000.bin       little-endian float32 packed parameters (step 30000)
  late_manifest.json       tensor table + source_checkpoint_sha256 + weights_sha256
  model_meta.json          architecture, vocab, key train curve points, freeze
                           hashes, train/dev/locked_test summaries, selection pools
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clock_math.probe_eval import load_model  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data" / "clock_math"
REPORT_DIR = PROJECT_ROOT / "reports" / "clock_math"
OUT_DIR = PROJECT_ROOT / "web" / "public" / "assets" / "clock_math"
CKPT_DIR = PROJECT_ROOT / "checkpoints" / "clock_math" / "1L_lr2e-3_wd1.0"

KEY_SNAPSHOT_STEPS = [0, 100, 200, 400, 800, 1200, 2000, 3000, 5000, 8000, 12000, 20000, 30000, 40000]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def export_weights(model, ckpt_path: Path, ckpt_sha: str, out_bin: Path, out_manifest: Path) -> dict:
    tensors = []
    chunks = []
    offset = 0
    for name, p in model.named_parameters():
        arr = p.detach().cpu().contiguous().numpy().astype("<f4", copy=True)
        data = arr.tobytes(order="C")
        n_elem = int(arr.size)
        assert offset % 4 == 0
        tensors.append(
            {
                "name": name,
                "shape": [int(x) for x in arr.shape],
                "dtype": "float32",
                "byteOffset": offset,
                "length": n_elem,
                "byteLength": len(data),
            }
        )
        chunks.append(data)
        offset += len(data)
    blob = b"".join(chunks)
    n_params = sum(t["length"] for t in tensors)
    assert n_params == sum(p.numel() for p in model.parameters()), n_params
    assert len(blob) == n_params * 4, (len(blob), n_params)
    weights_sha = sha256_bytes(blob)
    out_bin.write_bytes(blob)

    manifest = {
        "format": "neuroscalpel-clock-math-weights-v1",
        "specimen": "II_clock_math_mod23",
        "dtype": "float32",
        "endianness": "little",
        "byteLength": len(blob),
        "num_tensors": len(tensors),
        "total_elements": n_params,
        "sha256": weights_sha,
        "weights_sha256": weights_sha,
        "source_checkpoint": str(ckpt_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "source_checkpoint_sha256": ckpt_sha,
        "tensor_order": "row-major C-order float32, packed sequentially with 4-byte alignment",
        "tensors": tensors,
    }
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "weights_file": out_bin.name,
        "manifest_file": out_manifest.name,
        "byteLength": len(blob),
        "num_tensors": len(tensors),
        "total_elements": n_params,
        "sha256": weights_sha,
        "weights_sha256": weights_sha,
        "source_checkpoint": manifest["source_checkpoint"],
        "source_checkpoint_sha256": ckpt_sha,
    }


def _safe_float(text: str):
    v = float(text)
    return v if math.isfinite(v) else None


def load_key_curve_points(log_path: Path) -> list[dict]:
    wanted = set(KEY_SNAPSHOT_STEPS)
    points: dict[int, dict] = {}
    with open(log_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            step = int(p[0])
            if step in wanted:
                points[step] = {
                    "step": step,
                    "train_loss": _safe_float(p[1]),
                    "train_group_accuracy": _safe_float(p[2]),
                    "train_legal_prob_sum": _safe_float(p[3]),
                    "dev_loss": _safe_float(p[4]),
                    "dev_group_accuracy": _safe_float(p[5]),
                    "dev_legal_prob_sum": _safe_float(p[6]),
                    "lr": _safe_float(p[7]),
                    "wall_s": _safe_float(p[8]),
                }
    return [points[s] for s in sorted(points)]


def main() -> None:
    assert OUT_DIR.resolve() != (PROJECT_ROOT / "web" / "public" / "assets").resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((REPORT_DIR / "freeze_manifest.json").read_text(encoding="utf-8"))
    locked_report = json.loads((REPORT_DIR / "locked_test_report.json").read_text(encoding="utf-8"))
    data_meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))

    early_info = manifest["locked_checkpoints"]["early"]
    late_info = manifest["locked_checkpoints"]["late"]
    early_ckpt = PROJECT_ROOT / early_info["path"]
    late_ckpt = PROJECT_ROOT / late_info["path"]
    assert sha256_file(early_ckpt) == early_info["sha256"]
    assert sha256_file(late_ckpt) == late_info["sha256"]

    early_model, early_step, early_cfg = load_model(early_ckpt)
    late_model, late_step, late_cfg = load_model(late_ckpt)
    assert early_step == 5000 and late_step == 30000
    assert early_cfg == late_cfg

    early_export = export_weights(
        early_model, early_ckpt, early_info["sha256"],
        OUT_DIR / "early_step5000.bin", OUT_DIR / "early_manifest.json",
    )
    late_export = export_weights(
        late_model, late_ckpt, late_info["sha256"],
        OUT_DIR / "late_step30000.bin", OUT_DIR / "late_manifest.json",
    )

    curve_log = REPORT_DIR / "runs" / "1L_lr2e-3_wd1.0" / "train.log"
    key_curve = load_key_curve_points(curve_log)

    ref = manifest["train_dev_reference_metrics"]
    locked_snaps = locked_report["snapshots"]

    model_meta = {
        "schema_version": 1,
        "specimen": "II_clock_math_mod23",
        "project": "NeuroScalpel",
        "task": {
            "name": "clock_math_mod23",
            "description": "Given [a, b, =], predict (a + b) mod 23 at pos=2",
            "seq_len": 3,
            "pred_pos": 2,
            "mod": 23,
            "eq_token": 23,
            "vocab": "0..22 clock digits, 23 '=' symbol, 24..31 unused",
            "target": "(a + b) % 23",
            "n_ordered_problems_total": 529,
        },
        "model": {
            "name": "NeuroScalpel-ClockMath-1L4H",
            "architecture": "decoder-only Transformer, Pre-LN, explicit FP32 causal self-attention",
            "vocab_size": 32,
            "d_model": 64,
            "n_layers": 1,
            "n_heads": 4,
            "head_dim": 16,
            "d_ff": 128,
            "max_seq_len": 8,
            "ln_eps": 1e-5,
            "gelu": "approximate='tanh'",
            "params": int(early_model.count_params()),
            "tensors": int(early_export["num_tensors"]),
            "head_labels": ["L0H0", "L0H1", "L0H2", "L0H3"],
        },
        "training": {
            "run_name": manifest["training_run"]["run_name"],
            "data_seed": int(data_meta["seed"]),
            "train_seed": int(manifest["training_run"]["train_seed"]),
            "steps": int(manifest["training_run"]["steps"]),
            "full_batch": True,
            "optimizer": manifest["training_run"]["optimizer"],
            "locked": True,
            "retrained_after_freeze": False,
            "curve_log": "reports/clock_math/runs/1L_lr2e-3_wd1.0/train.log",
            "key_curve_points": key_curve,
        },
        "metric_conventions": manifest["training_run"]["metric_conventions"],
        "weights": {
            "early": {
                "step": 5000,
                "file": early_export["weights_file"],
                "manifest": early_export["manifest_file"],
                "byte_length": early_export["byteLength"],
                "num_tensors": early_export["num_tensors"],
                "total_elements": early_export["total_elements"],
                "weights_sha256": early_export["weights_sha256"],
                "source_checkpoint_sha256": early_export["source_checkpoint_sha256"],
            },
            "late": {
                "step": 30000,
                "file": late_export["weights_file"],
                "manifest": late_export["manifest_file"],
                "byte_length": late_export["byteLength"],
                "num_tensors": late_export["num_tensors"],
                "total_elements": late_export["total_elements"],
                "weights_sha256": late_export["weights_sha256"],
                "source_checkpoint_sha256": late_export["source_checkpoint_sha256"],
            },
        },
        "freeze": {
            "manifest": "reports/clock_math/freeze_manifest.json",
            "manifest_sha256": sha256_file(REPORT_DIR / "freeze_manifest.json"),
            "checkpoints": manifest["locked_checkpoints"],
            "data_files": manifest["data_splits"],
            "locked_test_evaluated_once": True,
            "policy": manifest["freeze_policy"],
        },
        "split_summary": {
            "train": {
                "file": "data/clock_math/train.jsonl",
                "sha256": manifest["data_splits"]["train"]["sha256"],
                "n_groups": 166,
                "n_ordered": 319,
                "early_step5000": ref["early_step5000"]["train"],
                "late_step30000": ref["late_step30000"]["train"],
            },
            "dev": {
                "file": "data/clock_math/dev.jsonl",
                "sha256": manifest["data_splits"]["dev"]["sha256"],
                "n_groups": 55,
                "n_ordered": 106,
                "early_step5000": ref["early_step5000"]["dev"],
                "late_step30000": ref["late_step30000"]["dev"],
            },
            "locked_test": {
                "file": "data/clock_math/locked_test.jsonl",
                "sha256": manifest["data_splits"]["locked_test"]["sha256"],
                "n_groups": 55,
                "n_ordered": 104,
                "early_step5000": {
                    "group_accuracy": locked_snaps["early_step5000"]["group_accuracy"],
                    "ordered_accuracy": locked_snaps["early_step5000"]["ordered_accuracy"],
                    "legal_prob_sum": locked_snaps["early_step5000"]["legal_prob_sum"],
                    "n_ordered_correct": locked_snaps["early_step5000"]["n_ordered_correct"],
                    "n_ordered": locked_snaps["early_step5000"]["n_ordered"],
                },
                "late_step30000": {
                    "group_accuracy": locked_snaps["late_step30000"]["group_accuracy"],
                    "ordered_accuracy": locked_snaps["late_step30000"]["ordered_accuracy"],
                    "legal_prob_sum": locked_snaps["late_step30000"]["legal_prob_sum"],
                    "n_ordered_correct": locked_snaps["late_step30000"]["n_ordered_correct"],
                    "n_ordered": locked_snaps["late_step30000"]["n_ordered"],
                },
                "early_vs_late": locked_report["early_vs_late"],
                "a_tier_final_verdict": locked_report["a_tier_final_verdict"],
                "report": "reports/clock_math/locked_test_report.json",
                "note": "Sealed test set; rows are NEVER part of dev/train selection pools.",
            },
        },
        "selection_pools": {
            "policy": (
                "All selection pools below come ONLY from dev.jsonl / train.jsonl. "
                "No locked_test problems are included; dev and locked_test are disjoint by swap-equivalence group."
            ),
            "source_manifest": "reports/clock_math/freeze_manifest.json",
            "dev_swap_wrong_to_right_groups": manifest["dev_selection_pools"]["swap_wrong_to_right_same_direction_groups"],
            "dev_both_versions_correct_groups": manifest["dev_selection_pools"]["dev_both_versions_correct_groups"],
            "dev_both_versions_correct_ordered_problems": manifest["dev_selection_pools"]["dev_both_versions_correct_ordered_problems"],
            "train_both_versions_correct_practice_problems": manifest["train_selection_pools"]["train_both_versions_correct_practice_problems"],
        },
        "assets": {
            "early_weights": "early_step5000.bin",
            "early_manifest": "early_manifest.json",
            "late_weights": "late_step30000.bin",
            "late_manifest": "late_manifest.json",
            "model_meta": "model_meta.json",
            "parity_fixtures": "web/tests/fixtures/clock_math_parity.json",
        },
    }
    (OUT_DIR / "model_meta.json").write_text(
        json.dumps(model_meta, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )

    print(f"[export-clock] out_dir = {OUT_DIR}")
    print(f"[export-clock] early_step5000.bin  {early_export['byteLength']:,} bytes  "
          f"sha256={early_export['weights_sha256']}  tensors={early_export['num_tensors']}")
    print(f"[export-clock] late_step30000.bin  {late_export['byteLength']:,} bytes  "
          f"sha256={late_export['weights_sha256']}  tensors={late_export['num_tensors']}")
    print(f"[export-clock] model_meta.json key curve points = {len(key_curve)}")
    print(f"[export-clock] selection pools: dev w2r groups={model_meta['selection_pools']['dev_swap_wrong_to_right_groups']['n_groups']}, "
          f"dev both-correct groups={model_meta['selection_pools']['dev_both_versions_correct_groups']['n_groups']}, "
          f"train practice={model_meta['selection_pools']['train_both_versions_correct_practice_problems']['n_ordered']}")


if __name__ == "__main__":
    main()
