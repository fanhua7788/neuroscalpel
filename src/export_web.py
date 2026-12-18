"""
NeuroScalpel Stage 2 — export locked Stage-1 weights + isolated data to
static frontend assets under web/public/assets/.

Outputs
-------
  weights.bin           compact little-endian float32 binary (294,016 bytes)
  manifest.json         tensor names, shapes, byteOffset, length, sha256
  model_meta.json       model config, seed=1337 / 60k provenance, checkpoint
                        sha256, markov 32-cycle rule, data/meta.json isolation
                        audit, full G1-v2 metrics + historical G1-v1 FAIL note,
                        parity_max_abs_diff placeholder (filled by parity test)
  cases.json            curated teaching cases: dev_idx=86/96/43 (dev_ind) +
                        2 auto-selected control_exhaustive_288 contrast cases
  eval_probes.json      <= 150 KB: 50 fixed-seed test_ind probes (+ j=1/j=2
                        patching pairs), 50 fixed-seed control probes, explicit
                        sample_size/source/seed + full official stage-1 tables
  parity_fixtures.json  complete PyTorch CPU FP32 reference logits/probs/attn
                        for all 4 states (baseline, zero ablation, corrupted,
                        clean->corrupted activation patching), induction +
                        control examples.

Run from neuroscalpel/:
    python -m src.export_web
    # or: python src/export_web.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.causal_scan import (  # noqa: E402
    JOINT_ROWS,
    PATCH_GROUPS,
    aggregate_patching,
    control_seq_points,
    default_modes,
    evaluate_ablation,
    evaluate_induction_baseline,
    induction_seq_points,
    load_ckpt,
    run_activation_patching,
)
from src.data import load_jsonl  # noqa: E402

SEED = 1337
PROBE_SAMPLE_SIZE = 50
EVAL_PROBES_MAX_BYTES = 150 * 1024
PARITY_MAX_SEQ_LEN = 64  # guard for asset sizes


# --------------------------------------------------------------------------- #
# JSON / numeric helpers                                                      #
# --------------------------------------------------------------------------- #
def to_py(obj: Any, nd: int | None = None) -> Any:
    """Convert numpy / torch scalars & arrays to JSON-safe Python types."""
    if isinstance(obj, dict):
        return {str(k): to_py(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v, nd) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_py(obj.tolist(), nd)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not np.isfinite(v):
            return None
        if nd is not None:
            v = round(v, nd)
        return v
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def write_json(path: Path, obj: Any, *, compact: bool = False) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        text = json.dumps(to_py(obj), ensure_ascii=False, separators=(",", ":"))
    else:
        text = json.dumps(to_py(obj), ensure_ascii=False, indent=2)
    path.write_text(text, encoding="utf-8")
    return path.stat().st_size


def _round_nested(t: torch.Tensor, nd: int = 7) -> list:
    arr = t.detach().cpu().float().numpy().astype(np.float64)
    return np.round(arr, nd).tolist()


def _softmax_probs(logits: torch.Tensor) -> torch.Tensor:
    return F.softmax(logits.float(), dim=-1)


def _top5(probs_row: torch.Tensor) -> list[dict]:
    vals, idxs = torch.topk(probs_row.float(), k=5)
    return [{"token": int(i), "prob": float(v)} for v, i in zip(vals.tolist(), idxs.tolist())]


# --------------------------------------------------------------------------- #
# 1. weights.bin + manifest.json                                              #
# --------------------------------------------------------------------------- #
def export_weights(model, ckpt_sha: str, out_dir: Path) -> dict:
    tensors: list[dict] = []
    chunks: list[bytes] = []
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
                "length": n_elem,          # number of float32 elements
                "byteLength": len(data),   # number of bytes
            }
        )
        chunks.append(data)
        offset += len(data)
    weights_bytes = b"".join(chunks)
    n_params = sum(t["length"] for t in tensors)
    assert n_params == sum(p.numel() for p in model.parameters()) == 73504, n_params
    assert len(weights_bytes) == n_params * 4 == 294016, len(weights_bytes)

    weights_sha = hashlib.sha256(weights_bytes).hexdigest()
    (out_dir / "weights.bin").write_bytes(weights_bytes)

    manifest = {
        "format": "neuroscalpel-weights-v1",
        "dtype": "float32",
        "endianness": "little",
        "byteLength": len(weights_bytes),
        "num_tensors": len(tensors),
        "total_elements": n_params,
        "sha256": weights_sha,
        "source_checkpoint": "checkpoints/model.pt",
        "source_checkpoint_sha256": ckpt_sha,
        "tensor_order": "row-major C-order float32, packed sequentially with 4-byte alignment",
        "tensors": tensors,
    }
    write_json(out_dir / "manifest.json", manifest)
    return {
        "weights_bytes": weights_bytes,
        "weights_sha256": weights_sha,
        "manifest": manifest,
        "n_params": n_params,
    }


# --------------------------------------------------------------------------- #
# 2. model_meta.json                                                          #
# --------------------------------------------------------------------------- #
def build_model_meta(
    model,
    ckpt: dict,
    ckpt_sha: str,
    data_meta: dict,
    g1_json: dict,
    weights_info: dict,
) -> dict:
    cfg = model.cfg
    n_params = int(weights_info["n_params"])
    iso = data_meta["isolation"]
    zero_overlap = (
        all(v == 0 for v in iso["full_sequence_overlap"].values())
        and all(v == 0 for v in iso["prefix_overlap_at_first_pred_pos"].values())
        and all(v == 0 for v in iso["prefix_overlap_all_induction_points"].values())
    )

    single = g1_json["single_g1"]
    v2 = g1_json["g1v2"]
    best = single["best_single_head"]
    g1_v1_note = (
        "历史 G1-v1（原始单头判定）按实记录为 FAIL：最佳单头 "
        f"{best['head']} 在 test_ind 诱导复制点上的平均有符号跌幅为 "
        f"{best['ind_mean_signed_drop_pp']:.2f} pp（< 40 pp 门槛），且未找到 "
        "src_attn > median 且消融跌幅 < 5 pp 的反直觉头。归纳电路由主备双头 "
        "L1H0+L1H3 分担，因此最终验收采用 G1-v2 双头教学版并 PASS；"
        "历史 FAIL 结论保留不改写。"
    )

    meta = {
        "schema_version": 1,
        "project": "NeuroScalpel",
        "stage": 2,
        "seed": SEED,
        "steps": int(ckpt.get("step", 60000)),
        "checkpoint_path": "checkpoints/model.pt",
        "checkpoint_sha256": ckpt_sha,
        "model": {
            "name": "NeuroScalpel-Tiny-2L4H",
            "architecture": "decoder-only Transformer, Pre-LN, explicit FP32 causal self-attention",
            "vocab_size": int(cfg.vocab_size),
            "d_model": int(cfg.d_model),
            "n_layers": int(cfg.n_layers),
            "n_heads": int(cfg.n_heads),
            "head_dim": int(cfg.d_model // cfg.n_heads),
            "d_ff": int(cfg.d_ff),
            "max_seq_len": int(cfg.max_seq_len),
            "ln_eps": float(cfg.ln_eps),
            "gelu": "approximate='tanh'",
            "params": n_params,
            "tensors": int(weights_info["manifest"]["num_tensors"]),
            "head_labels": [
                f"L{L}H{H}"
                for L in range(cfg.n_layers)
                for H in range(cfg.n_heads)
            ],
        },
        "training": {
            "seed": SEED,
            "steps": int(ckpt.get("step", 60000)),
            "locked": True,
            "retrained_in_stage_2": False,
            "note": "Stage-1 60k-step checkpoint is locked; Stage-2 only exports and tests parity.",
        },
        "weights": {
            "file": "weights.bin",
            "manifest": "manifest.json",
            "dtype": "float32",
            "endianness": "little",
            "byte_length": int(weights_info["manifest"]["byteLength"]),
            "num_tensors": int(weights_info["manifest"]["num_tensors"]),
            "total_elements": n_params,
            "sha256": weights_info["weights_sha256"],
        },
        "markov_rule": [int(x) for x in data_meta["markov_rule"]],
        "markov_rule_cycle": data_meta["markov_rule_cycle"],
        "data": {
            "meta_file": "data/meta.json",
            "meta": data_meta,
            "isolation_zero_overlap_verified": bool(zero_overlap),
            "splits": {
                "train": {"file": "data/train.jsonl", "n": int(data_meta["n_train"]), "role": "training only (unchanged seed stream)"},
                "dev_ind": {"file": "data/dev_ind.jsonl", "n": int(data_meta["n_dev_ind"]), "role": "development set (case selection only)"},
                "test_ind": {"file": "data/test_ind.jsonl", "n": int(data_meta["n_test_ind"]), "role": "unseen final test set"},
                "control_exhaustive_288": {
                    "file": "data/control_exhaustive_288.jsonl",
                    "n": int(data_meta["n_control_exhaustive"]),
                    "role": data_meta["control_exhaustive_role"],
                    "not_unseen_validation": True,
                },
            },
        },
        "g1": {
            "current_criterion": "G1-v2 dual-head teaching edition (main+backup L1H0+L1H3; local/control L1H2)",
            "current_verdict": v2["verdict"],
            "g1_v2": v2,
            "g1_v1_original_single_head": {
                "verdict": single["verdict"],
                "historical_fail": bool(single["verdict"] == "FAIL"),
                "explanation": g1_v1_note,
                "details": single,
            },
            "test_ind_baseline": g1_json["test_ind_baseline"],
            "control_288_baseline": g1_json["control_288_baseline"],
            "patching_test_j1": g1_json["patching_test_j1"],
            "patching_test_j2": g1_json["patching_test_j2"],
            "reports": {
                "summary_md": "reports/summary.md",
                "g1_selection_json": "reports/g1_selection.json",
            },
        },
        # Placeholder: filled by web/tests/parity.test.ts after cross-runtime check.
        "parity_max_abs_diff": None,
        "parity_status": "pending",
        "parity_protocol": {
            "hard_threshold_logits_max_abs": 1e-4,
            "target_stretch_logits_max_abs": 1e-5,
            "reference_runtime": "PyTorch CPU FP32 (explicit matmul, no fused attention)",
            "reference_torch_num_threads": int(torch.get_num_threads()),
            "engine": "pure TypeScript Float32Array (web/src/engine/)",
            "fixtures": "parity_fixtures.json",
            "report_path": "reports/parity_report.json",
        },
        "assets": {
            "weights": "weights.bin",
            "manifest": "manifest.json",
            "model_meta": "model_meta.json",
            "cases": "cases.json",
            "eval_probes": "eval_probes.json",
            "parity_fixtures": "parity_fixtures.json",
        },
    }
    return meta


# --------------------------------------------------------------------------- #
# 3. cases.json                                                               #
# --------------------------------------------------------------------------- #
def _eval_point_probs(model, tokens: list[int], pred_pos: int, target_tok: int,
                      zero_heads: set[tuple[int, int]] | None = None) -> dict:
    logits = _logits_for_single(model, tokens, zero_heads=zero_heads)
    probs = _softmax_probs(logits)
    row_logits = logits[pred_pos]
    row_probs = probs[pred_pos]
    return {
        "prob": float(row_probs[target_tok]),
        "top1_ok": int(int(row_logits.argmax()) == target_tok),
        "top1_tok": int(row_logits.argmax()),
        "top5": _top5(row_probs),
    }


def _logits_for_single(model, tokens: list[int], zero_heads=None) -> torch.Tensor:
    x = torch.tensor([tokens], dtype=torch.int64)
    with torch.no_grad():
        logits, _, _ = model(x, zero_heads=zero_heads or None)
    return logits[0].float()


def _patch_logits(model, tokens_clean: list[int], tokens_corrupted: list[int],
                  pred_pos: int, head_pairs: list[tuple[int, int]]) -> torch.Tensor:
    clean_x = torch.tensor([tokens_clean], dtype=torch.int64)
    with torch.no_grad():
        _, heads_clean, _ = model(clean_x)
        patch_list = [
            {
                "layer": L,
                "head": H,
                "pos": pred_pos,
                "z_src": heads_clean[L][H][0, pred_pos, :].detach().clone(),
            }
            for L, H in head_pairs
        ]
        corr_x = torch.tensor([tokens_corrupted], dtype=torch.int64)
        logits, _, _ = model(corr_x, patch_list=patch_list)
    return logits[0].float()


DEV_CASE_SPECS = [
    (
        86,
        "first_screen_two_beat_first_cut_and_experiment_3_main",
        ["first_screen_two_beat_first_cut", "experiment_3_main_case"],
        "首屏两拍首刀 / 实验三主病例",
    ),
    (
        96,
        "experiment_2_induction",
        ["experiment_2_induction_case"],
        "实验二诱导病例",
    ),
    (
        43,
        "single_head_dominant_contrast",
        ["single_head_dominant_contrast_case"],
        "单头主导对比病例",
    ),
]


def build_dev_case(model, dev_rows: list[dict], pair: dict, dev_idx: int,
                   role: str, roles: list[str], role_zh: str) -> dict:
    row = dev_rows[dev_idx]
    assert int(pair["pair_idx"]) == dev_idx
    tokens_clean = list(pair["tokens_clean"])
    tokens_corrupted = list(pair["tokens_corrupted"])
    assert tokens_clean == row["tokens"]
    pred_pos = int(pair["pred_pos"])
    target_tok = int(pair["target_tok"])

    clean_m = _eval_point_probs(model, tokens_clean, pred_pos, target_tok)
    corr_m = _eval_point_probs(model, tokens_corrupted, pred_pos, target_tok)
    z_h0 = _eval_point_probs(model, tokens_clean, pred_pos, target_tok, {(1, 0)})
    z_h3 = _eval_point_probs(model, tokens_clean, pred_pos, target_tok, {(1, 3)})
    z_h2 = _eval_point_probs(model, tokens_clean, pred_pos, target_tok, {(1, 2)})
    z_both = _eval_point_probs(model, tokens_clean, pred_pos, target_tok, {(1, 0), (1, 3)})

    patched: dict[str, dict] = {}
    for gname, head_pairs in PATCH_GROUPS:
        plogits = _patch_logits(model, tokens_clean, tokens_corrupted, pred_pos, head_pairs)
        pprobs = _softmax_probs(plogits)
        row_l = plogits[pred_pos]
        row_p = pprobs[pred_pos]
        patched[gname] = {
            "prob": float(row_p[target_tok]),
            "top1_ok": int(int(row_l.argmax()) == target_tok),
            "top1_tok": int(row_l.argmax()),
            "top5": _top5(row_p),
        }

    p_clean = clean_m["prob"]
    p_corr = corr_m["prob"]
    recovery = lambda p: (p - p_corr) / max(p_clean - p_corr, 1e-6)  # noqa: E731

    return {
        "case_id": f"dev_{dev_idx:03d}_{int(pair['j'])}",
        "source": "dev_ind",
        "dev_idx": dev_idx,
        "j": int(pair["j"]),
        "role": role,
        "roles": roles,
        "role_zh": role_zh,
        "track": "induction",
        "tokens_clean": tokens_clean,
        "tokens_corrupted": tokens_corrupted,
        "length": len(tokens_clean),
        "pred_pos": pred_pos,
        "target_pos": int(pair["target_pos"]),
        "target_tok": target_tok,
        "src_a_pos": int(pair["src_a_pos"]),
        "src_b_pos": int(pair["src_b_pos"]),
        "src_a_tok": int(pair["src_a_tok"]),
        "src_b_tok": int(pair["src_b_tok"]),
        "corrupted_tok": int(pair["corrupted_tok"]),
        "induction_points": row["induction_points"],
        "metrics": {
            "p_clean": clean_m["prob"],
            "top1_clean": clean_m["top1_ok"],
            "p_zero_L1H0": z_h0["prob"],
            "top1_zero_L1H0": z_h0["top1_ok"],
            "p_zero_L1H3": z_h3["prob"],
            "top1_zero_L1H3": z_h3["top1_ok"],
            "p_zero_L1H2": z_h2["prob"],
            "top1_zero_L1H2": z_h2["top1_ok"],
            "p_zero_L1H0_L1H3": z_both["prob"],
            "top1_zero_L1H0_L1H3": z_both["top1_ok"],
            "p_corr": corr_m["prob"],
            "top1_corr": corr_m["top1_ok"],
            "p_patch_H0": patched["H0"]["prob"],
            "p_patch_H3": patched["H3"]["prob"],
            "p_patch_H0H3": patched["H0+H3"]["prob"],
            "p_patch_H0H2H3": patched["H0+H2+H3"]["prob"],
            "top1_patch_H0": patched["H0"]["top1_ok"],
            "top1_patch_H3": patched["H3"]["top1_ok"],
            "top1_patch_H0H3": patched["H0+H3"]["top1_ok"],
            "top1_patch_H0H2H3": patched["H0+H2+H3"]["top1_ok"],
            "recovery_H0H3": float(recovery(patched["H0+H3"]["prob"])),
            "recovery_H0H2H3": float(recovery(patched["H0+H2+H3"]["prob"])),
        },
        "top5": {
            "clean": clean_m["top5"],
            "corrupted": corr_m["top5"],
            "zero_L1H3": z_h3["top5"],
            "zero_L1H0": z_h0["top5"],
            "zero_L1H2": z_h2["top5"],
            "zero_L1H0_L1H3": z_both["top5"],
            "patch_H0H3": patched["H0+H3"]["top5"],
        },
    }


def _control_scan_stats(model, row: dict, rule: np.ndarray) -> dict:
    toks = list(row["tokens"])
    length = len(toks)
    tgts = [int(rule[toks[i]]) for i in range(length - 1)]
    base_logits = _logits_for_single(model, toks)
    base_probs = _softmax_probs(base_logits)
    h2_logits = _logits_for_single(model, toks, zero_heads={(1, 2)})
    h2_probs = _softmax_probs(h2_logits)
    both_logits = _logits_for_single(model, toks, zero_heads={(1, 0), (1, 3)})
    both_probs = _softmax_probs(both_logits)

    base_p = [float(base_probs[i, tgts[i]]) for i in range(length - 1)]
    h2_p = [float(h2_probs[i, tgts[i]]) for i in range(length - 1)]
    both_p = [float(both_probs[i, tgts[i]]) for i in range(length - 1)]
    flips_base = [i for i in range(length - 1) if int(base_logits[i].argmax()) != tgts[i]]
    flips_h2 = [i for i in range(length - 1) if int(h2_logits[i].argmax()) != tgts[i]]
    flips_both = [i for i in range(length - 1) if int(both_logits[i].argmax()) != tgts[i]]
    return {
        "tokens": toks,
        "length": length,
        "targets": tgts,
        "base_logits": base_logits,
        "base_probs": base_probs,
        "h2_logits": h2_logits,
        "h2_probs": h2_probs,
        "both_logits": both_logits,
        "both_probs": both_probs,
        "base_p": base_p,
        "h2_p": h2_p,
        "both_p": both_p,
        "flips_base": flips_base,
        "flips_h2": flips_h2,
        "flips_both": flips_both,
        "mean_p_base": float(np.mean(base_p)),
        "mean_p_h2": float(np.mean(h2_p)),
        "mean_p_both": float(np.mean(both_p)),
        "min_p_both": float(np.min(both_p)),
        "mean_abs_h2_pp": float(np.mean([abs(h2_p[i] - base_p[i]) for i in range(length - 1)])) * 100.0,
        "mean_abs_both_pp": float(np.mean([abs(both_p[i] - base_p[i]) for i in range(length - 1)])) * 100.0,
        "mean_signed_drop_h2_pp": float(np.mean([(base_p[i] - h2_p[i]) for i in range(length - 1)])) * 100.0,
        "mean_signed_drop_both_pp": float(np.mean([(base_p[i] - both_p[i]) for i in range(length - 1)])) * 100.0,
        "frac_gt_5pp_both": float(np.mean([abs(both_p[i] - base_p[i]) * 100.0 > 5.0 for i in range(length - 1)])),
    }


def select_control_cases(model, control_rows: list[dict], rule: np.ndarray) -> tuple[list[dict], dict]:
    """Automatically select 2 clear control contrast cases from control_exhaustive_288.

    Selection criteria (fixed, deterministic):
      * length in [24, 28]
      * baseline Top-1 correct at all prediction positions
      * zero ablation L1H2 causes >= 1 prediction position Top-1 failure
      * zero ablation L1H0+L1H3 keeps ALL Top-1 correct, mean target prob >= 0.96,
        and mean |Δp| <= 2.0 pp
      * rank by contrast_score = (mean|Δp| L1H2 - mean|Δp| L1H0+L1H3) + 5 * n_top1_fail_L1H2
      * prefer distinct sequence lengths for the 2 picked cases (coverage)
    """
    candidates: list[dict] = []
    for idx, row in enumerate(control_rows):
        length = len(row["tokens"])
        if not (24 <= length <= 28):
            continue
        st = _control_scan_stats(model, row, rule)
        ok = (
            len(st["flips_base"]) == 0
            and len(st["flips_h2"]) >= 1
            and len(st["flips_both"]) == 0
            and st["mean_p_both"] >= 0.96
            and st["mean_abs_both_pp"] <= 2.0
        )
        if not ok:
            continue
        score = (st["mean_abs_h2_pp"] - st["mean_abs_both_pp"]) + 5.0 * len(st["flips_h2"])
        candidates.append({"idx": idx, "row": row, "stats": st, "score": score})

    candidates.sort(key=lambda c: (-c["score"], c["row"]["control_id"]))
    assert len(candidates) >= 2, "not enough control contrast candidates"

    selected: list[dict] = []
    first = candidates[0]
    selected.append(first)
    # Prefer a different start token (no shared prefix) and a different length.
    pool_second = [
        c for c in candidates[1:] if int(c["row"]["start"]) != int(first["row"]["start"])
    ] or candidates[1:]
    second = next(
        (c for c in pool_second if c["row"]["length"] != first["row"]["length"]),
        pool_second[0],
    )
    selected.append(second)

    cases_out: list[dict] = []
    for rank, cand in enumerate(selected, start=1):
        row = cand["row"]
        st = cand["stats"]
        toks = st["tokens"]
        length = st["length"]
        targets = st["targets"]
        # Highlight position: among positions where L1H2 flips Top-1, pick the
        # clearest contrast (highest p_both - p_h2; tie-break smaller pred_pos).
        flip_positions = st["flips_h2"]
        highlight = max(
            flip_positions,
            key=lambda i: (st["both_p"][i] - st["h2_p"][i], -i),
        )
        positions = []
        for i in range(length - 1):
            tgt = targets[i]
            positions.append(
                {
                    "pred_pos": i,
                    "target_pos": i + 1,
                    "target_tok": tgt,
                    "p_clean": st["base_p"][i],
                    "p_zero_L1H2": st["h2_p"][i],
                    "p_zero_L1H0_L1H3": st["both_p"][i],
                    "top1_tok_clean": int(st["base_logits"][i].argmax()),
                    "top1_tok_zero_L1H2": int(st["h2_logits"][i].argmax()),
                    "top1_tok_zero_L1H0_L1H3": int(st["both_logits"][i].argmax()),
                    "top1_clean_ok": int(int(st["base_logits"][i].argmax()) == tgt),
                    "top1_zero_L1H2_ok": int(int(st["h2_logits"][i].argmax()) == tgt),
                    "top1_zero_L1H0_L1H3_ok": int(int(st["both_logits"][i].argmax()) == tgt),
                }
            )
        case = {
            "case_id": f"control_{row['control_id']}",
            "source": "control_exhaustive_288",
            "control_idx": int(cand["idx"]),
            "control_id": row["control_id"],
            "start": int(row["start"]),
            "length": int(length),
            "j": None,
            "j_note": "control track follows the known 32-cycle Markov rule; no repeated substring / copy position j exists",
            "role": "control_contrast_L1H2_sensitive",
            "roles": ["control_contrast_L1H2_sensitive"],
            "role_zh": "对照组：剪 L1H2 翻车、剪 L1H0+L1H3 稳定",
            "track": "control",
            "eval_role": row.get("eval_role", "known_local_rule_exhaustive_control"),
            "tokens": toks,
            "tokens_clean": toks,
            "pred_pos": int(highlight),
            "target_pos": int(highlight + 1),
            "target_tok": int(targets[highlight]),
            "highlight_pred_pos": int(highlight),
            "highlight_top1_tok_zero_L1H2": int(st["h2_logits"][highlight].argmax()),
            "metrics": {
                "p_clean": st["base_p"][highlight],
                "p_zero_L1H2": st["h2_p"][highlight],
                "p_zero_L1H0_L1H3": st["both_p"][highlight],
                "top1_clean": int(int(st["base_logits"][highlight].argmax()) == targets[highlight]),
                "top1_zero_L1H2": int(int(st["h2_logits"][highlight].argmax()) == targets[highlight]),
                "top1_zero_L1H0_L1H3": int(int(st["both_logits"][highlight].argmax()) == targets[highlight]),
                "n_positions": int(length - 1),
                "p_base_mean": st["mean_p_base"],
                "L1H2_mean_prob": st["mean_p_h2"],
                "L1H2_top1_ablated": float((length - 1 - len(st["flips_h2"])) / (length - 1)),
                "L1H2_top1_fail_count": int(len(st["flips_h2"])),
                "L1H2_top1_fail_positions": [int(x) for x in st["flips_h2"]],
                "L1H2_mean_abs_change_pp": st["mean_abs_h2_pp"],
                "L1H2_mean_signed_drop_pp": st["mean_signed_drop_h2_pp"],
                "L1H0_L1H3_mean_prob": st["mean_p_both"],
                "L1H0_L1H3_min_prob": st["min_p_both"],
                "L1H0_L1H3_top1_ablated": 1.0,
                "L1H0_L1H3_mean_abs_change_pp": st["mean_abs_both_pp"],
                "L1H0_L1H3_mean_signed_drop_pp": st["mean_signed_drop_both_pp"],
                "L1H0_L1H3_frac_gt_5pp": st["frac_gt_5pp_both"],
            },
            "selection_rank": int(rank),
            "selection_score": float(cand["score"]),
            "positions": positions,
        }
        cases_out.append(case)

    selection_meta = {
        "control_candidates_pool": int(
            sum(1 for r in control_rows if 24 <= len(r["tokens"]) <= 28)
        ),
        "control_candidates_passing": int(len(candidates)),
        "control_criteria": {
            "length_range": [24, 28],
            "baseline_all_top1_correct": True,
            "L1H2_top1_fail_count_min": 1,
            "L1H0_L1H3_all_top1_correct": True,
            "L1H0_L1H3_mean_target_prob_min": 0.96,
            "L1H0_L1H3_mean_abs_change_pp_max": 2.0,
            "ranking_score": "(mean_abs_change_pp(L1H2) - mean_abs_change_pp(L1H0+L1H3)) + 5 * n_top1_fail(L1H2)",
            "distinct_start_tokens_preferred_for_two_picks": True,
            "distinct_lengths_preferred_for_two_picks": True,
            "highlight_position": "among L1H2 Top-1 failure positions, maximize p_zero_L1H0_L1H3 - p_zero_L1H2",
        },
    }
    return cases_out, selection_meta


def build_cases_asset(model, data_dir: Path, rule: np.ndarray) -> dict:
    dev_rows = load_jsonl(data_dir / "dev_ind.jsonl")
    pairs_dev_j2 = load_jsonl(data_dir / "pairs_dev_j2.jsonl")
    pairs_by_idx = {int(p["pair_idx"]): p for p in pairs_dev_j2}
    control_rows = load_jsonl(data_dir / "control_exhaustive_288.jsonl")

    dev_cases = []
    for dev_idx, role, roles, role_zh in DEV_CASE_SPECS:
        case = build_dev_case(
            model, dev_rows, pairs_by_idx[dev_idx], dev_idx, role, roles, role_zh
        )
        dev_cases.append(case)

    control_cases, selection_meta = select_control_cases(model, control_rows, rule)
    return {
        "schema_version": 1,
        "description": (
            "Curated teaching cases. All induction cases come from data/dev_ind.jsonl "
            "(j=2 point from pairs_dev_j2.jsonl); all control cases come from "
            "data/control_exhaustive_288.jsonl. Every case explicitly labels source and "
            "copy position j (control track: j=null, no copy point)."
        ),
        "sources": {
            "dev_ind": {"file": "data/dev_ind.jsonl", "n": len(dev_rows), "role": "development set (case selection only)"},
            "control_exhaustive_288": {
                "file": "data/control_exhaustive_288.jsonl",
                "n": len(control_rows),
                "role": "known_local_rule_exhaustive_control (NOT unseen validation)",
            },
        },
        "selection": selection_meta,
        "cases": dev_cases + control_cases,
    }


# --------------------------------------------------------------------------- #
# 4. eval_probes.json (<= 150 KB)                                             #
# --------------------------------------------------------------------------- #
def build_eval_probes(model, data_dir: Path, rule: np.ndarray, seed: int) -> dict:
    test_ind = load_jsonl(data_dir / "test_ind.jsonl")
    control_rows = load_jsonl(data_dir / "control_exhaustive_288.jsonl")
    pairs_j1 = load_jsonl(data_dir / "pairs_test_j1.jsonl")
    pairs_j2 = load_jsonl(data_dir / "pairs_test_j2.jsonl")

    ind_indices = sorted(
        int(x)
        for x in np.random.default_rng(seed).choice(
            len(test_ind), size=PROBE_SAMPLE_SIZE, replace=False
        )
    )
    ctrl_indices = sorted(
        int(x)
        for x in np.random.default_rng(seed).choice(
            len(control_rows), size=PROBE_SAMPLE_SIZE, replace=False
        )
    )

    def compact_pair(p: dict) -> dict:
        return {
            "pair_idx": int(p["pair_idx"]),
            "split": p["split"],
            "j": int(p["j"]),
            "pred_pos": int(p["pred_pos"]),
            "target_pos": int(p["target_pos"]),
            "target_tok": int(p["target_tok"]),
            "src_a_pos": int(p["src_a_pos"]),
            "src_b_pos": int(p["src_b_pos"]),
            "src_a_tok": int(p["src_a_tok"]),
            "src_b_tok": int(p["src_b_tok"]),
            "corrupted_tok": int(p["corrupted_tok"]),
            "tokens_clean": p["tokens_clean"],
            "tokens_corrupted": p["tokens_corrupted"],
        }

    induction_probes = []
    for k, idx in enumerate(ind_indices):
        row = test_ind[idx]
        induction_probes.append(
            {
                "probe_idx": k,
                "test_idx": idx,
                "source": "test_ind",
                "tokens": row["tokens"],
                "induction_points": row["induction_points"],
                "j1_pair": compact_pair(pairs_j1[idx]),
                "j2_pair": compact_pair(pairs_j2[idx]),
            }
        )

    control_probes = []
    for k, idx in enumerate(ctrl_indices):
        row = control_rows[idx]
        control_probes.append(
            {
                "probe_idx": k,
                "control_idx": idx,
                "source": "control_exhaustive_288",
                "control_id": row["control_id"],
                "start": int(row["start"]),
                "length": int(row["length"]),
                "tokens": row["tokens"],
                "eval_role": row.get("eval_role", "known_local_rule_exhaustive_control"),
            }
        )

    # ---- Full official Stage-1 tables (recomputed from locked model) ----
    test_base = evaluate_induction_baseline(model, test_ind)
    modes = default_modes(model.cfg.n_layers, model.cfg.n_heads)
    ind_stats = evaluate_ablation(model, induction_seq_points(test_ind), modes)
    ctrl_stats = evaluate_ablation(model, control_seq_points(control_rows, rule), modes)
    agg_j1 = aggregate_patching(run_activation_patching(model, pairs_j1, "test_j1"))
    agg_j2 = aggregate_patching(run_activation_patching(model, pairs_j2, "test_j2"))

    single_modes = [f"L{L}H{H}" for L in range(model.cfg.n_layers) for H in range(model.cfg.n_heads)]

    official = {
        "test_ind_500": {
            "source_file": "data/test_ind.jsonl",
            "role": "unseen_test_induction",
            "n_sequences": len(test_ind),
            "n_copy_points": int(test_base["all"]["n"]),
            "baseline": test_base,
            "zero_head_ablation": {k: ind_stats[k] for k in single_modes},
            "joint_ablation": {label: ind_stats[key] for label, key in JOINT_ROWS},
            "activation_patching_j1": agg_j1,
            "activation_patching_j2": agg_j2,
        },
        "control_exhaustive_288": {
            "source_file": "data/control_exhaustive_288.jsonl",
            "role": "known_local_rule_exhaustive_control (NOT unseen validation)",
            "n_sequences": len(control_rows),
            "n_prediction_points": int(ctrl_stats["baseline"]["n"]),
            "baseline": ctrl_stats["baseline"],
            "zero_head_ablation": {k: ctrl_stats[k] for k in single_modes},
            "joint_ablation": {label: ctrl_stats[key] for label, key in JOINT_ROWS},
        },
    }

    probes = {
        "schema_version": 1,
        "description": (
            "Frozen evaluation probe subset for front-end batch scan and G2 timing tests. "
            "50 test_ind induction probes (each with j=1 and j=2 clean/corrupted patching pairs) "
            "+ 50 control_exhaustive_288 control probes. Full official Stage-1 summary tables are "
            "embedded for cross-checking."
        ),
        "sample_size": {"induction": PROBE_SAMPLE_SIZE, "control": PROBE_SAMPLE_SIZE},
        "seed": int(seed),
        "sampling": {
            "seed": int(seed),
            "method": (
                "numpy.random.default_rng(seed).choice(n, size=50, replace=False) "
                "independently per track; sampled indices sorted ascending"
            ),
            "induction": {
                "source_file": "data/test_ind.jsonl",
                "n_total": len(test_ind),
                "n_sampled": PROBE_SAMPLE_SIZE,
                "role": "unseen_test_induction",
                "sampled_indices": ind_indices,
            },
            "control": {
                "source_file": "data/control_exhaustive_288.jsonl",
                "n_total": len(control_rows),
                "n_sampled": PROBE_SAMPLE_SIZE,
                "role": "known_local_rule_exhaustive_control",
                "sampled_indices": ctrl_indices,
            },
        },
        "caveats": {
            "control": (
                "对照 50 条是已知 32-环局部规则穷举全量 288 条（control_exhaustive_288.jsonl）"
                "中的固定种子抽样，属于已知局部规则穷举对照（known_local_rule_exhaustive_control），"
                "并非未见验证集（NOT an unseen validation set）。"
            ),
            "induction": (
                "50 条诱导探针来自未见测试集 test_ind.jsonl（500 条）的固定种子无放回抽样；"
                "j=1 / j=2 移植对直接取自 pairs_test_j1/j2，仅篡改 src_b_pos 一处 token，"
                "且 pred_pos = target_pos - 1。"
            ),
            "control_target_rule": (
                "control 序列每个位置 i (0..length-2) 的目标 token = markov_rule[tokens[i]]，"
                "markov_rule 见 model_meta.json。"
            ),
        },
        "induction_probes": induction_probes,
        "control_probes": control_probes,
        "official_full_tables": official,
    }
    return to_py(probes, nd=8)


# --------------------------------------------------------------------------- #
# 5. parity_fixtures.json                                                     #
# --------------------------------------------------------------------------- #
ZERO_COMBOS = [
    ("zero_L1H3", ["L1H3"]),
    ("zero_L1H0", ["L1H0"]),
    ("zero_L1H2", ["L1H2"]),
    ("zero_L1H0_L1H3", ["L1H0", "L1H3"]),
]
PATCH_COMBOS = [
    ("patch_H0", ["L1H0"]),
    ("patch_H3", ["L1H3"]),
    ("patch_H0_H3", ["L1H0", "L1H3"]),
    ("patch_H0_H2_H3", ["L1H0", "L1H2", "L1H3"]),
]


def _parse_head_label(label: str) -> tuple[int, int]:
    # e.g. "L1H3" -> (1, 3)
    assert label.startswith("L") and "H" in label
    L, H = label[1:].split("H")
    return int(L), int(H)


def _reference_output(model, tokens: list[int], zero_heads: set[tuple[int, int]] | None = None,
                      patch_list: list[dict] | None = None) -> dict:
    x = torch.tensor([tokens], dtype=torch.int64)
    with torch.no_grad():
        logits, _heads, attn = model(
            x, zero_heads=zero_heads or None, patch_list=patch_list, return_head_attn=True
        )
    logits = logits[0].float()
    probs = F.softmax(logits, dim=-1)
    n_layers = int(model.cfg.n_layers)
    n_heads = int(model.cfg.n_heads)
    return {
        "logits": _round_nested(logits, 7),
        "probs": _round_nested(probs, 7),
        "attention": [
            [_round_nested(attn[L][h][0], 7) for h in range(n_heads)]
            for L in range(n_layers)
        ],
    }


def _build_fixture_runs(model, tokens_clean: list[int], tokens_corrupted: list[int] | None,
                        pred_pos: int | None) -> list[dict]:
    runs: list[dict] = []
    # ① Baseline on clean input
    runs.append(
        {
            "run_id": "baseline_clean",
            "state": "baseline",
            "input": "clean",
            "zero_heads": [],
            "patch_heads": [],
            "patch_pos": None,
            **_reference_output(model, tokens_clean),
        }
    )
    # ② Zero ablation (single L1H3 / L1H0 / L1H2 + joint L1H0+L1H3)
    for name, labels in ZERO_COMBOS:
        zset = {_parse_head_label(lbl) for lbl in labels}
        runs.append(
            {
                "run_id": name,
                "state": "zero_ablation",
                "input": "clean",
                "zero_heads": labels,
                "patch_heads": [],
                "patch_pos": None,
                **_reference_output(model, tokens_clean, zero_heads=zset),
            }
        )
    if tokens_corrupted is None:
        return runs

    assert pred_pos is not None
    # ③ Corrupted input forward
    runs.append(
        {
            "run_id": "corrupted",
            "state": "corrupted",
            "input": "corrupted",
            "zero_heads": [],
            "patch_heads": [],
            "patch_pos": None,
            **_reference_output(model, tokens_corrupted),
        }
    )
    # ④ Clean -> corrupted multi-head activation patching at pred_pos
    clean_x = torch.tensor([tokens_clean], dtype=torch.int64)
    with torch.no_grad():
        _logits_clean, heads_clean, _attn_clean = model(clean_x)
    for name, labels in PATCH_COMBOS:
        patch_list = []
        for lbl in labels:
            L, H = _parse_head_label(lbl)
            patch_list.append(
                {
                    "layer": L,
                    "head": H,
                    "pos": pred_pos,
                    "z_src": heads_clean[L][H][0, pred_pos, :].detach().clone(),
                }
            )
        runs.append(
            {
                "run_id": name,
                "state": "activation_patching",
                "input": "corrupted",
                "zero_heads": [],
                "patch_heads": labels,
                "patch_pos": int(pred_pos),
                **_reference_output(model, tokens_corrupted, patch_list=patch_list),
            }
        )
    return runs


def build_parity_fixtures(model, data_dir: Path, control_cases: list[dict]) -> dict:
    pairs_test_j1 = load_jsonl(data_dir / "pairs_test_j1.jsonl")
    pairs_dev_j2 = load_jsonl(data_dir / "pairs_dev_j2.jsonl")

    fixtures: list[dict] = []

    # Fixture 1: dev_idx=86 j=2 induction pair (experiment 3 main case)
    dev86 = pairs_dev_j2[86]
    assert int(dev86["pair_idx"]) == 86 and int(dev86["j"]) == 2
    fixtures.append(
        {
            "fixture_id": "induction_dev086_j2",
            "track": "induction",
            "source": "dev_ind",
            "source_index": 86,
            "j": int(dev86["j"]),
            "description": "dev_idx=86 j=2 clean/corrupted pair (first-screen two-beat + experiment 3 main case)",
            "length": len(dev86["tokens_clean"]),
            "tokens_clean": dev86["tokens_clean"],
            "tokens_corrupted": dev86["tokens_corrupted"],
            "pred_pos": int(dev86["pred_pos"]),
            "target_pos": int(dev86["target_pos"]),
            "target_tok": int(dev86["target_tok"]),
            "src_a_pos": int(dev86["src_a_pos"]),
            "src_b_pos": int(dev86["src_b_pos"]),
            "src_a_tok": int(dev86["src_a_tok"]),
            "src_b_tok": int(dev86["src_b_tok"]),
            "corrupted_tok": int(dev86["corrupted_tok"]),
            "runs": _build_fixture_runs(
                model,
                list(dev86["tokens_clean"]),
                list(dev86["tokens_corrupted"]),
                int(dev86["pred_pos"]),
            ),
        }
    )

    # Fixture 2: test_ind index 0, j=1 induction pair
    t0 = pairs_test_j1[0]
    assert int(t0["pair_idx"]) == 0 and int(t0["j"]) == 1
    fixtures.append(
        {
            "fixture_id": "induction_test000_j1",
            "track": "induction",
            "source": "test_ind",
            "source_index": 0,
            "j": int(t0["j"]),
            "description": "test_ind[0] j=1 clean/corrupted pair (G1-v2 patching criterion point)",
            "length": len(t0["tokens_clean"]),
            "tokens_clean": t0["tokens_clean"],
            "tokens_corrupted": t0["tokens_corrupted"],
            "pred_pos": int(t0["pred_pos"]),
            "target_pos": int(t0["target_pos"]),
            "target_tok": int(t0["target_tok"]),
            "src_a_pos": int(t0["src_a_pos"]),
            "src_b_pos": int(t0["src_b_pos"]),
            "src_a_tok": int(t0["src_a_tok"]),
            "src_b_tok": int(t0["src_b_tok"]),
            "corrupted_tok": int(t0["corrupted_tok"]),
            "runs": _build_fixture_runs(
                model,
                list(t0["tokens_clean"]),
                list(t0["tokens_corrupted"]),
                int(t0["pred_pos"]),
            ),
        }
    )

    # Fixtures 3-4: the two auto-selected control contrast cases
    for ci, case in enumerate(control_cases):
        tokens = list(case["tokens"])
        fixtures.append(
            {
                "fixture_id": f"control_{case['control_id']}",
                "track": "control",
                "source": "control_exhaustive_288",
                "source_index": int(case["control_idx"]),
                "control_id": case["control_id"],
                "j": None,
                "description": (
                    "control_exhaustive_288 contrast case: L1H2 ablation flips Top-1, "
                    "L1H0+L1H3 ablation keeps high confidence (no corrupted pair; "
                    "baseline/zero ablation states only)"
                ),
                "length": len(tokens),
                "tokens_clean": tokens,
                "tokens_corrupted": None,
                "pred_pos": int(case["highlight_pred_pos"]),
                "target_pos": int(case["highlight_pred_pos"] + 1),
                "target_tok": int(case["target_tok"]),
                "src_a_pos": None,
                "src_b_pos": None,
                "src_a_tok": None,
                "src_b_tok": None,
                "corrupted_tok": None,
                "runs": _build_fixture_runs(model, tokens, None, None),
            }
        )

    return {
        "schema_version": 1,
        "description": (
            "Complete PyTorch CPU FP32 reference outputs (full logits [T,32], softmax probs [T,32], "
            "attention [2][4][T][T]) for cross-runtime parity testing. Covers all 4 run states: "
            "baseline, zero_head_ablation (L1H3/L1H0/L1H2/L1H0+L1H3), corrupted input, and "
            "clean->corrupted multi-head activation patching (H0/H3/H0+H3/H0+H2+H3) on induction "
            "examples, plus baseline/zero ablation on control examples."
        ),
        "reference": {
            "runtime": "PyTorch CPU FP32",
            "torch_version": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "dtype": "float32",
            "explicit_matmul": True,
            "fused_attention": False,
            "float_rounding_decimals": 7,
            "note": (
                "Reference is generated with torch.set_num_threads(1) for deterministic "
                "MKL reduction order (multi-threaded MKL can vary K-split accumulation by ~1e-5)."
            ),
        },
        "tolerance": {
            "hard_max_abs_logit": 1e-4,
            "target_stretch_max_abs_logit": 1e-5,
            "probs_max_abs": 1e-4,
            "attention_max_abs": 1e-4,
        },
        "states": ["baseline", "zero_ablation", "corrupted", "activation_patching"],
        "fixtures": fixtures,
    }


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/model.pt")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--report-dir", default="reports")
    ap.add_argument("--out-dir", default="web/public/assets")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    data_dir = Path(args.data_dir)
    report_dir = Path(args.report_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Deterministic PyTorch CPU reference: single-thread MKL avoids K-split
    # accumulation drift (~1e-5) across thread counts / machines.
    torch.set_num_threads(1)
    print(f"[export] torch threads = {torch.get_num_threads()} (deterministic FP32 reference)")

    ckpt_bytes = ckpt_path.read_bytes()
    ckpt_sha = hashlib.sha256(ckpt_bytes).hexdigest()
    sha_file = ckpt_path.parent / "sha256.txt"
    if sha_file.exists():
        recorded = sha_file.read_text(encoding="utf-8").strip()
        if recorded != ckpt_sha:
            raise SystemExit(
                f"checkpoint sha256 mismatch: file={recorded} computed={ckpt_sha}"
            )
    print(f"[export] checkpoint sha256 = {ckpt_sha}")

    model, ckpt = load_ckpt(ckpt_path)
    data_meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    rule = np.array(data_meta["markov_rule"], dtype=np.int64)
    g1_path = report_dir / "g1_selection.json"
    if not g1_path.exists():
        raise SystemExit(f"missing {g1_path}; run src/causal_scan.py first")
    g1_json = json.loads(g1_path.read_text(encoding="utf-8"))
    if g1_json.get("checkpoint_sha256") and g1_json["checkpoint_sha256"] != ckpt_sha:
        raise SystemExit("g1_selection.json checkpoint_sha256 does not match locked checkpoint")

    # ---- 1. weights.bin + manifest.json ----
    weights_info = export_weights(model, ckpt_sha, out_dir)
    print(
        f"[export] weights.bin = {len(weights_info['weights_bytes']):,} bytes "
        f"({weights_info['manifest']['num_tensors']} tensors, "
        f"{weights_info['n_params']:,} params), sha256={weights_info['weights_sha256'][:16]}..."
    )

    # ---- 2. model_meta.json ----
    model_meta = build_model_meta(model, ckpt, ckpt_sha, data_meta, g1_json, weights_info)
    size_meta = write_json(out_dir / "model_meta.json", model_meta)
    print(f"[export] model_meta.json = {size_meta:,} bytes  (parity_max_abs_diff=null placeholder)")

    # ---- 3. cases.json ----
    cases = build_cases_asset(model, data_dir, rule)
    size_cases = write_json(out_dir / "cases.json", cases)
    print(f"[export] cases.json = {size_cases:,} bytes ({len(cases['cases'])} cases)")
    for c in cases["cases"]:
        print(
            f"         - {c['case_id']} source={c['source']} j={c['j']} role={c['role']} "
            f"len={c['length']}"
        )

    # ---- 4. eval_probes.json (<= 150 KB) ----
    probes = build_eval_probes(model, data_dir, rule, args.seed)
    size_probes = write_json(out_dir / "eval_probes.json", probes, compact=True)
    print(
        f"[export] eval_probes.json = {size_probes:,} bytes "
        f"(limit {EVAL_PROBES_MAX_BYTES:,} bytes; "
        f"induction={probes['sample_size']['induction']} control={probes['sample_size']['control']} seed={probes['seed']})"
    )
    if size_probes > EVAL_PROBES_MAX_BYTES:
        raise SystemExit(
            f"eval_probes.json is {size_probes} bytes > limit {EVAL_PROBES_MAX_BYTES} bytes"
        )

    # ---- 5. parity_fixtures.json ----
    control_cases = [c for c in cases["cases"] if c["source"] == "control_exhaustive_288"]
    fixtures = build_parity_fixtures(model, data_dir, control_cases)
    size_fixtures = write_json(out_dir / "parity_fixtures.json", fixtures, compact=True)
    n_runs = sum(len(f["runs"]) for f in fixtures["fixtures"])
    states = sorted({r["state"] for f in fixtures["fixtures"] for r in f["runs"]})
    print(
        f"[export] parity_fixtures.json = {size_fixtures:,} bytes "
        f"({len(fixtures['fixtures'])} fixtures, {n_runs} runs, states={states})"
    )

    print("\n[export] asset summary:")
    for fn in [
        "weights.bin",
        "manifest.json",
        "model_meta.json",
        "cases.json",
        "eval_probes.json",
        "parity_fixtures.json",
    ]:
        p = out_dir / fn
        print(f"  {fn:24s} {p.stat().st_size:>10,d} bytes")


if __name__ == "__main__":
    main()
