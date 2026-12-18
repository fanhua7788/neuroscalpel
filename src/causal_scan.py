"""
NeuroScalpel Stage 1 — audit-fixed, strictly isolated evaluation + G1-v2
dual-head teaching edition.

Checkpoint: checkpoints/model.pt (60k steps, seed=1337) is NOT retrained.
Data split used here:
  * test_ind.jsonl                 500 unseen induction sequences (seed+3_000_000 stream)
  * dev_ind.jsonl                  200 dev induction sequences (seed+1_000_000 stream;
                                   used ONLY for front-end case selection, never for test stats)
  * control_exhaustive_288.jsonl   288 = 32 starts × lengths 24..32 of the known local rule
                                   (known_local_rule_exhaustive_control; NOT unseen val)

Indexing convention (audit fix):
    logits[pos - 1] predicts tokens[pos]  →  every metric reads logits /
    softmax at pred_pos = target_pos - 1 and attention query row pred_pos:
        attn[pred_pos, src_b_pos]

Outputs (reports/):
  zero_head_ablation.csv      single-head (8 heads) ablation on test_ind / control_288
  joint_ablation.csv          headset ablation (L1H0, L1H3, L1H0+L1H3, L1H2, all8, ...)
  activation_patching.csv     pair-level patching for H0, H3, H0+H3, H0+H2+H3
                              on test_j1 / test_j2 / dev_j2
  dev_case_candidates.json    5 curated j=2 dev cases for the front-end guided demo
  g1_selection.json           machine-readable verdicts (original G1 + G1-v2)
  summary.md                  full report
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_jsonl, set_global_seed                          # noqa: E402
from src.model import CausalTransformer, ModelConfig                      # noqa: E402


# --------------------------------------------------------------------------- #
# Constants                                                                   #
# --------------------------------------------------------------------------- #
PATCH_GROUPS = [
    ("H0", [(1, 0)]),
    ("H3", [(1, 3)]),
    ("H0+H3", [(1, 0), (1, 3)]),
    ("H0+H2+H3", [(1, 0), (1, 2), (1, 3)]),
]

JOINT_ROWS = [
    ("L1H0", "L1H0"),
    ("L1H3", "L1H3"),
    ("L1H0+L1H3", "L1H0+L1H3"),
    ("L1H2", "L1H2"),
    ("L1H0+L1H2+L1H3", "L1H0+L1H2+L1H3"),
    ("all8", "all8"),
]

TRACK_IND = "test_ind_all_copy_points"
TRACK_CTRL = "control_exhaustive_288"


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #
def load_ckpt(ckpt_path: str | os.PathLike[str]) -> tuple[CausalTransformer, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = CausalTransformer(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def _logits_for(model: CausalTransformer, toks: list[int],
                zero_heads: frozenset | None = None) -> torch.Tensor:
    x = torch.tensor([toks], dtype=torch.int64)
    with torch.no_grad():
        logits, _, _ = model(x, zero_heads=zero_heads or None)
    return logits[0].float()


def _probs_at_row(logits_row: torch.Tensor, tgt: int) -> float:
    return float(F.softmax(logits_row.float(), dim=-1)[tgt])


def induction_seq_points(test_rows: list[dict]) -> list[tuple[list[int], list[tuple[int, int]]]]:
    out = []
    for r in test_rows:
        toks = r["tokens"]
        pts = []
        for pt in r["induction_points"]:
            pred_pos = int(pt["pred_pos"])
            assert pred_pos == int(pt["target_pos"]) - 1
            pts.append((pred_pos, int(pt["target_tok"])))
        out.append((toks, pts))
    return out


def control_seq_points(control_rows: list[dict], rule: np.ndarray):
    out = []
    for r in control_rows:
        toks = r["tokens"]
        pts = [(i, int(rule[toks[i]])) for i in range(len(toks) - 1)]
        out.append((toks, pts))
    return out


# --------------------------------------------------------------------------- #
# Baseline on test_ind (overall / j=1 / j>=2)                                 #
# --------------------------------------------------------------------------- #
def evaluate_induction_baseline(model: CausalTransformer, rows: list[dict]) -> dict:
    buckets = {"all": [], "j1": [], "j2plus": []}
    for r in rows:
        toks = r["tokens"]
        logits = _logits_for(model, toks)
        probs = F.softmax(logits, dim=-1)
        top1 = logits.argmax(dim=-1)
        for idx, pt in enumerate(r["induction_points"]):
            j = idx + 1
            pred_pos = int(pt["pred_pos"])
            tgt = int(pt["target_tok"])
            rec = (float(probs[pred_pos, tgt]), int(int(top1[pred_pos]) == tgt))
            buckets["all"].append(rec)
            buckets["j1" if j == 1 else "j2plus"].append(rec)
    out = {}
    for key, vals in buckets.items():
        n = len(vals)
        out[key] = {
            "n": n,
            "mean_prob": float(np.mean([v[0] for v in vals])) if n else float("nan"),
            "top1": float(np.mean([v[1] for v in vals])) if n else float("nan"),
        }
    return out


# --------------------------------------------------------------------------- #
# Ablation (single heads + headsets) on any track points                      #
# --------------------------------------------------------------------------- #
def default_modes(n_layers: int = 2, n_heads: int = 4) -> dict[str, frozenset]:
    modes: dict[str, frozenset] = {}
    for L in range(n_layers):
        for H in range(n_heads):
            modes[f"L{L}H{H}"] = frozenset({(L, H)})
    modes["L1H0+L1H3"] = frozenset({(1, 0), (1, 3)})
    modes["L1H0+L1H2+L1H3"] = frozenset({(1, 0), (1, 2), (1, 3)})
    modes["all8"] = frozenset((L, H) for L in range(n_layers) for H in range(n_heads))
    modes["baseline"] = frozenset()
    return modes


def evaluate_ablation(
    model: CausalTransformer,
    seq_points: list[tuple[list[int], list[tuple[int, int]]]],
    modes: dict[str, frozenset],
) -> dict[str, dict]:
    acc = {
        name: {
            "base_prob": [], "abl_prob": [], "drop_pp": [], "abs_pp": [],
            "logit_drop": [], "top1_base": [], "top1_abl": [],
        }
        for name in modes
    }
    for toks, pts in seq_points:
        base_logits = _logits_for(model, toks)
        base_probs = F.softmax(base_logits, dim=-1)
        base_top1 = base_logits.argmax(dim=-1)
        for name, zset in modes.items():
            if zset:
                ab_logits = _logits_for(model, toks, zero_heads=zset)
                ab_probs = F.softmax(ab_logits, dim=-1)
                ab_top1 = ab_logits.argmax(dim=-1)
            else:
                ab_logits, ab_probs, ab_top1 = base_logits, base_probs, base_top1
            d = acc[name]
            for pred_pos, tgt in pts:
                pb = float(base_probs[pred_pos, tgt])
                pa = float(ab_probs[pred_pos, tgt])
                d["base_prob"].append(pb)
                d["abl_prob"].append(pa)
                d["drop_pp"].append((pb - pa) * 100.0)
                d["abs_pp"].append(abs(pa - pb) * 100.0)
                d["logit_drop"].append(float(base_logits[pred_pos, tgt] - ab_logits[pred_pos, tgt]))
                d["top1_base"].append(int(int(base_top1[pred_pos]) == tgt))
                d["top1_abl"].append(int(int(ab_top1[pred_pos]) == tgt))

    out: dict[str, dict] = {}
    for name, d in acc.items():
        n = len(d["drop_pp"])
        out[name] = {
            "n": n,
            "mean_prob_base": float(np.mean(d["base_prob"])) if n else float("nan"),
            "mean_prob_ablated": float(np.mean(d["abl_prob"])) if n else float("nan"),
            "top1_base": float(np.mean(d["top1_base"])) if n else float("nan"),
            "top1_ablated": float(np.mean(d["top1_abl"])) if n else float("nan"),
            "mean_signed_drop_pp": float(np.mean(d["drop_pp"])) if n else float("nan"),
            "mean_abs_change_pp": float(np.mean(d["abs_pp"])) if n else float("nan"),
            "frac_gt_5pp": float(np.mean([x > 5.0 for x in d["abs_pp"]])) if n else float("nan"),
            "mean_logit_drop": float(np.mean(d["logit_drop"])) if n else float("nan"),
        }
    return out


def write_zero_head_csv(path: Path, ind_stats: dict, ctrl_stats: dict) -> None:
    fields = [
        "track", "layer", "head", "n_points", "mean_prob_base", "top1_base",
        "mean_prob_ablated", "top1_ablated", "mean_signed_drop_pp",
        "mean_abs_change_pp", "frac_gt_5pp", "mean_logit_drop",
    ]
    rows_out = []
    for track_label, stats in ((TRACK_IND, ind_stats), (TRACK_CTRL, ctrl_stats)):
        for key, st in stats.items():
            if not (key.startswith("L") and "H" in key and "+" not in key and key != "all8"):
                continue
            layer = int(key[1])
            head = int(key.split("H")[1])
            rows_out.append({
                "track": track_label, "layer": layer, "head": head,
                "n_points": st["n"], "mean_prob_base": st["mean_prob_base"],
                "top1_base": st["top1_base"], "mean_prob_ablated": st["mean_prob_ablated"],
                "top1_ablated": st["top1_ablated"],
                "mean_signed_drop_pp": st["mean_signed_drop_pp"],
                "mean_abs_change_pp": st["mean_abs_change_pp"],
                "frac_gt_5pp": st["frac_gt_5pp"],
                "mean_logit_drop": st["mean_logit_drop"],
            })
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_out)


def write_joint_csv(path: Path, ind_stats: dict, ctrl_stats: dict) -> None:
    fields = [
        "track", "headset", "n_points", "mean_prob_base", "top1_base",
        "mean_prob_ablated", "top1_ablated", "mean_signed_drop_pp",
        "mean_abs_change_pp", "frac_gt_5pp", "mean_logit_drop",
    ]
    rows_out = []
    for track_label, stats in ((TRACK_IND, ind_stats), (TRACK_CTRL, ctrl_stats)):
        for label, key in JOINT_ROWS:
            st = stats[key]
            rows_out.append({
                "track": track_label, "headset": label,
                "n_points": st["n"], "mean_prob_base": st["mean_prob_base"],
                "top1_base": st["top1_base"], "mean_prob_ablated": st["mean_prob_ablated"],
                "top1_ablated": st["top1_ablated"],
                "mean_signed_drop_pp": st["mean_signed_drop_pp"],
                "mean_abs_change_pp": st["mean_abs_change_pp"],
                "frac_gt_5pp": st["frac_gt_5pp"],
                "mean_logit_drop": st["mean_logit_drop"],
            })
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_out)


# --------------------------------------------------------------------------- #
# Activation patching                                                         #
# --------------------------------------------------------------------------- #
def run_activation_patching(
    model: CausalTransformer,
    pairs: list[dict],
    split_name: str,
) -> list[dict]:
    rows_out: list[dict] = []
    for pair in pairs:
        clean = torch.tensor([pair["tokens_clean"]], dtype=torch.int64)
        corr = torch.tensor([pair["tokens_corrupted"]], dtype=torch.int64)
        pred_pos = int(pair["pred_pos"])
        target_tok = int(pair["target_tok"])

        with torch.no_grad():
            logits_clean, heads_clean, _ = model(clean)
            logits_corr, _, _ = model(corr)

        p_clean = _probs_at_row(logits_clean[0, pred_pos], target_tok)
        p_corr = _probs_at_row(logits_corr[0, pred_pos], target_tok)
        clean_top1 = int(int(logits_clean[0, pred_pos].argmax()) == target_tok)
        corr_top1 = int(int(logits_corr[0, pred_pos].argmax()) == target_tok)

        for gname, head_list in PATCH_GROUPS:
            patch_list = [
                {
                    "layer": L, "head": H, "pos": pred_pos,
                    "z_src": heads_clean[L][H][0, pred_pos, :].detach().clone(),
                }
                for L, H in head_list
            ]
            with torch.no_grad():
                logits_p, _, _ = model(corr, patch_list=patch_list)
            p_patch = _probs_at_row(logits_p[0, pred_pos], target_tok)
            patch_top1 = int(int(logits_p[0, pred_pos].argmax()) == target_tok)
            rescue_pp = (p_patch - p_corr) * 100.0
            recovery_rate = (p_patch - p_corr) / max(p_clean - p_corr, 1e-6)

            rows_out.append({
                "split": split_name,
                "j": int(pair["j"]),
                "pair_idx": int(pair["pair_idx"]),
                "head_group": gname,
                "pred_pos": pred_pos,
                "target_pos": int(pair["target_pos"]),
                "target_tok": target_tok,
                "src_a_pos": int(pair["src_a_pos"]),
                "src_b_pos": int(pair["src_b_pos"]),
                "prob_clean": p_clean,
                "prob_corrupted": p_corr,
                "prob_patched": p_patch,
                "rescue_pp": rescue_pp,
                "recovery_rate": recovery_rate,
                "clean_top1": clean_top1,
                "corrupted_top1": corr_top1,
                "patched_top1": patch_top1,
            })
    return rows_out


def aggregate_patching(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for gname, _ in PATCH_GROUPS:
        rs = [r for r in rows if r["head_group"] == gname]
        n = len(rs)
        if n == 0:
            continue
        sum_damage = sum(r["prob_clean"] - r["prob_corrupted"] for r in rs)
        sum_rescue = sum(r["prob_patched"] - r["prob_corrupted"] for r in rs)
        agg_recovery = (sum_rescue / sum_damage) if sum_damage > 1e-12 else float("nan")
        subset = [r for r in rs if (r["prob_clean"] - r["prob_corrupted"]) >= 0.10]
        subset_mean_recovery = (
            float(np.mean([r["recovery_rate"] for r in subset])) if subset else float("nan")
        )
        out[gname] = {
            "n": n,
            "mean_prob_clean": float(np.mean([r["prob_clean"] for r in rs])),
            "mean_prob_corrupted": float(np.mean([r["prob_corrupted"] for r in rs])),
            "mean_prob_patched": float(np.mean([r["prob_patched"] for r in rs])),
            "mean_rescue_pp": float(np.mean([r["rescue_pp"] for r in rs])),
            "aggregate_recovery_rate": float(agg_recovery),
            "patched_top1_rate": float(np.mean([r["patched_top1"] for r in rs])),
            "clean_top1_rate": float(np.mean([r["clean_top1"] for r in rs])),
            "corrupted_top1_rate": float(np.mean([r["corrupted_top1"] for r in rs])),
            "subset_n": len(subset),
            "subset_mean_recovery": subset_mean_recovery,
            "sum_damage": float(sum_damage),
            "sum_rescue": float(sum_rescue),
        }
    return out


def write_patching_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "split", "j", "pair_idx", "head_group", "pred_pos", "target_pos",
        "target_tok", "src_a_pos", "src_b_pos", "prob_clean", "prob_corrupted",
        "prob_patched", "rescue_pp", "recovery_rate", "clean_top1",
        "corrupted_top1", "patched_top1",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- #
# Aux: L0 previous-token attention & src-position attention (test_ind)        #
# --------------------------------------------------------------------------- #
def l0_previous_token_attention(model: CausalTransformer, rows: list[dict]) -> list[dict]:
    n_heads = model.cfg.n_heads
    sums = [0.0] * n_heads
    counts = [0] * n_heads
    for r in rows:
        toks = r["tokens"]
        x = torch.tensor([toks], dtype=torch.int64)
        with torch.no_grad():
            _, _, attn_all = model(x, return_head_attn=True)
        for H in range(n_heads):
            a = attn_all[0][H][0]
            for t in range(1, len(toks)):
                sums[H] += a[t, t - 1].item()
                counts[H] += 1
    return [
        {
            "layer": 0, "head": H,
            "mean_prev_tok_attn": sums[H] / counts[H] if counts[H] else float("nan"),
            "n": counts[H],
        }
        for H in range(n_heads)
    ]


def induction_src_position_attention(model: CausalTransformer, rows: list[dict]) -> list[dict]:
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    sums = [[0.0] * n_heads for _ in range(n_layers)]
    counts = [[0] * n_heads for _ in range(n_layers)]
    for r in rows:
        toks = r["tokens"]
        x = torch.tensor([toks], dtype=torch.int64)
        with torch.no_grad():
            _, _, attn_all = model(x, return_head_attn=True)
        for L in range(n_layers):
            for H in range(n_heads):
                a = attn_all[L][H][0]
                for pt in r["induction_points"]:
                    pred_pos = int(pt["pred_pos"])
                    src_b_pos = int(pt["src_b_pos"])
                    sums[L][H] += a[pred_pos, src_b_pos].item()
                    counts[L][H] += 1
    out = []
    for L in range(n_layers):
        for H in range(n_heads):
            out.append({
                "layer": L, "head": H,
                "mean_src_pos_attn": sums[L][H] / counts[L][H] if counts[L][H] else float("nan"),
                "n": counts[L][H],
            })
    return out


# --------------------------------------------------------------------------- #
# Verdicts: original single-head G1 + G1-v2 dual-head teaching edition        #
# --------------------------------------------------------------------------- #
def compute_verdicts(
    test_base: dict,
    ind_stats: dict,
    ctrl_stats: dict,
    agg_test_j1: dict,
    agg_test_j2: dict,
    src_attn_rows: list[dict],
) -> dict:
    # ---- Original single-head G1 ----
    attn_idx = {(r["layer"], r["head"]): r["mean_src_pos_attn"] for r in src_attn_rows}
    attn_vals = [v for v in attn_idx.values() if np.isfinite(v)]
    attn_median = float(np.median(attn_vals)) if attn_vals else float("nan")

    best_single = None
    single_hero_met = []
    for key in ("L1H0", "L1H1", "L1H2", "L1H3"):
        st_i, st_c = ind_stats[key], ctrl_stats[key]
        # patching rescue for this single head: use j=1/j=2 test aggregates
        # (max over splits); only L1H0/L1H3 have dedicated single-head groups.
        rescues = []
        group_name = {"L1H0": "H0", "L1H3": "H3"}.get(key)
        if group_name is not None:
            for agg in (agg_test_j1, agg_test_j2):
                if group_name in agg:
                    rescues.append(agg[group_name]["mean_rescue_pp"])
        best_rescue = max(rescues) if rescues else float("nan")
        ok = (
            st_i["mean_signed_drop_pp"] >= 40.0
            and st_c["mean_abs_change_pp"] <= 5.0
            and best_rescue > 0.0
        )
        rec = {
            "head": key,
            "ind_mean_signed_drop_pp": st_i["mean_signed_drop_pp"],
            "ctrl_mean_abs_change_pp": st_c["mean_abs_change_pp"],
            "best_patching_mean_rescue_pp": best_rescue,
            "meets_hero_criterion": bool(ok),
        }
        if best_single is None or st_i["mean_signed_drop_pp"] > best_single["ind_mean_signed_drop_pp"]:
            best_single = rec
        if ok:
            single_hero_met.append(rec)

    # counter-intuitive: high src attention (> median) but induction ablation drop < 5 pp
    counter = None
    for key in ("L1H0", "L1H1", "L1H2", "L1H3"):
        L, H = 1, int(key[-1])
        ind_drop = ind_stats[key]["mean_signed_drop_pp"]
        attn_v = attn_idx.get((L, H), float("nan"))
        if np.isfinite(attn_v) and attn_v > attn_median and ind_drop < 5.0:
            if counter is None or attn_v > counter["src_attn"]:
                counter = {
                    "head": key, "src_attn": float(attn_v),
                    "ind_mean_signed_drop_pp": float(ind_drop),
                }
    single_hero_pass = len(single_hero_met) > 0
    counter_pass = counter is not None
    single_g1_pass = single_hero_pass and counter_pass

    reason_parts = []
    if not single_hero_pass:
        reason_parts.append(
            "No single Layer-1 head meets the hero criterion (induction signed drop "
            "≥ 40 pp, control mean|Δp| ≤ 5 pp, positive patching rescue); best single "
            f"head is {best_single['head']} with induction drop "
            f"{best_single['ind_mean_signed_drop_pp']:.2f} pp. "
            "The induction circuit is split across the main+backup pair L1H0 and L1H3 "
            "(see G1-v2)."
        )
    if not counter_pass:
        reason_parts.append(
            "No counter-intuitive head (src_attn > median with induction ablation "
            "drop < 5 pp) is found."
        )
    single_reason = (
        "Original single-head G1 criteria satisfied."
        if single_g1_pass else " ".join(reason_parts)
    )

    # ---- G1-v2 (dual-head teaching edition) ----
    v2_top1 = test_base["all"]["top1"]
    v2_ind_drop = ind_stats["L1H0+L1H3"]["mean_signed_drop_pp"]
    v2_ctrl_abs = ctrl_stats["L1H0+L1H3"]["mean_abs_change_pp"]
    v2_ctrl_frac = ctrl_stats["L1H0+L1H3"]["frac_gt_5pp"]
    v2_patch_j1 = agg_test_j1["H0+H3"]["aggregate_recovery_rate"]

    criteria = [
        {
            "id": "V2-1",
            "criterion": "test_ind 全体复制点 Top-1 ≥ 90%",
            "measured": f"{v2_top1 * 100:.2f}%",
            "threshold": "≥ 90%",
            "value": float(v2_top1),
            "pass": bool(v2_top1 >= 0.90),
        },
        {
            "id": "V2-2",
            "criterion": "test_ind 诱导复制点：联合消融 L1H0+L1H3 平均有符号跌幅 ≥ 40 pp",
            "measured": f"{v2_ind_drop:.2f} pp",
            "threshold": "≥ 40 pp",
            "value": float(v2_ind_drop),
            "pass": bool(v2_ind_drop >= 40.0),
        },
        {
            "id": "V2-3",
            "criterion": "穷举 288 对照：L1H0+L1H3 消融平均绝对概率变化 mean(|Δp|) ≤ 5 pp",
            "measured": f"{v2_ctrl_abs:.3f} pp (|Δp|>5pp: {v2_ctrl_frac * 100:.2f}%)",
            "threshold": "≤ 5 pp",
            "value": float(v2_ctrl_abs),
            "pass": bool(v2_ctrl_abs <= 5.0),
        },
        {
            "id": "V2-4",
            "criterion": "激活移植 j=1：H0+H3 汇总恢复率 Σ(p_patch−p_corr)/Σ(p_clean−p_corr) ≥ 50%",
            "measured": f"{v2_patch_j1 * 100:.2f}%",
            "threshold": "≥ 50%",
            "value": float(v2_patch_j1),
            "pass": bool(v2_patch_j1 >= 0.50),
        },
    ]

    return {
        "single_g1": {
            "verdict": "PASS" if single_g1_pass else "FAIL",
            "hero_criterion_pass": bool(single_hero_pass),
            "counter_criterion_pass": bool(counter_pass),
            "best_single_head": best_single,
            "single_heads_meeting_hero": single_hero_met,
            "counter_intuitive_head": counter,
            "src_attn_median": attn_median,
            "reason": single_reason,
        },
        "g1v2": {
            "verdict": "PASS" if all(c["pass"] for c in criteria) else "FAIL",
            "criteria": criteria,
        },
    }


# --------------------------------------------------------------------------- #
# Dev case pool + selection of 5 j=2 front-end guided candidates              #
# --------------------------------------------------------------------------- #
def build_dev_case_pool(model: CausalTransformer, dev_pairs: list[dict]) -> list[dict]:
    pool: list[dict] = []
    for pair in dev_pairs:
        clean = torch.tensor([pair["tokens_clean"]], dtype=torch.int64)
        corr = torch.tensor([pair["tokens_corrupted"]], dtype=torch.int64)
        pred_pos = int(pair["pred_pos"])
        tgt = int(pair["target_tok"])

        with torch.no_grad():
            logits_clean, heads_clean, _ = model(clean)
            logits_corr, _, _ = model(corr)

        p_clean = _probs_at_row(logits_clean[0, pred_pos], tgt)
        top1_clean = int(int(logits_clean[0, pred_pos].argmax()) == tgt)
        p_corr = _probs_at_row(logits_corr[0, pred_pos], tgt)
        top1_corr = int(int(logits_corr[0, pred_pos].argmax()) == tgt)

        # zero ablations
        z_h0 = _logits_for(model, pair["tokens_clean"], zero_heads={(1, 0)})
        z_h3 = _logits_for(model, pair["tokens_clean"], zero_heads={(1, 3)})
        z_both = _logits_for(model, pair["tokens_clean"], zero_heads={(1, 0), (1, 3)})
        p_z_h0 = _probs_at_row(z_h0[pred_pos], tgt)
        p_z_h3 = _probs_at_row(z_h3[pred_pos], tgt)
        p_z_both = _probs_at_row(z_both[pred_pos], tgt)
        top1_z_h3 = int(int(z_h3[pred_pos].argmax()) == tgt)
        top1_z_both = int(int(z_both[pred_pos].argmax()) == tgt)
        top1_z_h0 = int(int(z_h0[pred_pos].argmax()) == tgt)

        # patching from clean into corrupted at pred_pos for H0, H3, H0+H3
        def patch_group(head_list):
            pl = [
                {
                    "layer": L, "head": H, "pos": pred_pos,
                    "z_src": heads_clean[L][H][0, pred_pos, :].detach().clone(),
                }
                for L, H in head_list
            ]
            with torch.no_grad():
                lp, _, _ = model(corr, patch_list=pl)
            return lp[0, pred_pos]

        row_h0 = patch_group([(1, 0)])
        row_h3 = patch_group([(1, 3)])
        row_both = patch_group([(1, 0), (1, 3)])
        p_patch_h0 = _probs_at_row(row_h0, tgt)
        p_patch_h3 = _probs_at_row(row_h3, tgt)
        p_patch_both = _probs_at_row(row_both, tgt)
        top1_patch_both = int(int(row_both.argmax()) == tgt)

        recovery_both = (p_patch_both - p_corr) / max(p_clean - p_corr, 1e-6)

        pool.append({
            "dev_idx": int(pair["pair_idx"]),
            "j": int(pair["j"]),
            "pred_pos": pred_pos,
            "target_pos": int(pair["target_pos"]),
            "target_tok": tgt,
            "src_a_pos": int(pair["src_a_pos"]),
            "src_b_pos": int(pair["src_b_pos"]),
            "src_a_tok": int(pair["src_a_tok"]),
            "src_b_tok": int(pair["src_b_tok"]),
            "corrupted_tok": int(pair["corrupted_tok"]),
            "tokens_clean": pair["tokens_clean"],
            "tokens_corrupted": pair["tokens_corrupted"],
            "p_clean": p_clean,
            "p_zero_L1H0": p_z_h0,
            "p_zero_L1H3": p_z_h3,
            "p_zero_L1H0_L1H3": p_z_both,
            "p_corr": p_corr,
            "p_patch_H0": p_patch_h0,
            "p_patch_H3": p_patch_h3,
            "p_patch_H0H3": p_patch_both,
            "top1_clean": top1_clean,
            "top1_zero_L1H0": top1_z_h0,
            "top1_zero_L1H3": top1_z_h3,
            "top1_zero_L1H0_L1H3": top1_z_both,
            "top1_corr": top1_corr,
            "top1_patch_H0H3": top1_patch_both,
            "recovery_H0H3": recovery_both,
        })
    return pool


def select_dev_cases(pool: list[dict], k: int = 5) -> dict:
    """Select k best j=2 guided-demo cases.

    Desired story: clean prediction is clear → pruning L1H3 significantly
    lowers target probability → pruning L1H0 on top of that causes complete
    collapse → patching L1H0+L1H3 into the corrupted sequence strongly
    rescues.

    Strict gates (initial):
      1) clean_top1 == 1 and p_clean >= 0.80
      2) drop from L1H3 pruning: p_clean - p_zero_L1H3 >= 0.15
      3) joint L1H0+L1H3 prune collapses: p_zero_both <= 0.10
         and p_zero_L1H3 - p_zero_both >= 0.15
      4) patching both heads rescues: p_patch_H0H3 >= 0.50 and
         recovery_H0H3 >= 0.50
    """
    def score(c: dict) -> float:
        drop_h3 = max(c["p_clean"] - c["p_zero_L1H3"], 0.0)
        drop_both_vs_h3 = max(c["p_zero_L1H3"] - c["p_zero_L1H0_L1H3"], 0.0)
        collapse = max(c["p_clean"] - c["p_zero_L1H0_L1H3"], 0.0)
        rescue = max(c["p_patch_H0H3"] - c["p_corr"], 0.0)
        clean_top1_bonus = 1.0 if (c["top1_clean"] == 1 and c["top1_zero_L1H0_L1H3"] == 0) else 0.0
        return (
            1.0 * c["p_clean"]
            + 1.0 * drop_h3
            + 1.0 * drop_both_vs_h3
            + 0.8 * collapse
            + 1.0 * rescue
            + 1.0 * c["p_patch_H0H3"]
            + clean_top1_bonus
        )

    def passes_strict(c: dict) -> bool:
        return (
            c["top1_clean"] == 1
            and c["p_clean"] >= 0.80
            and (c["p_clean"] - c["p_zero_L1H3"]) >= 0.15
            and c["p_zero_L1H0_L1H3"] <= 0.10
            and (c["p_zero_L1H3"] - c["p_zero_L1H0_L1H3"]) >= 0.15
            and c["p_patch_H0H3"] >= 0.50
            and c["recovery_H0H3"] >= 0.50
        )

    strict = [c for c in pool if passes_strict(c)]
    strict.sort(key=score, reverse=True)
    chosen = strict[:k]
    used_gate = "strict"
    if len(chosen) < k:
        # relaxed fill: rank remaining clean-correct cases by score
        rest = [c for c in pool if c not in chosen and c["top1_clean"] == 1]
        rest.sort(key=score, reverse=True)
        chosen += rest[: k - len(chosen)]
        used_gate = "strict + relaxed_score_fill"
    if len(chosen) < k:
        rest = [c for c in pool if c not in chosen]
        rest.sort(key=score, reverse=True)
        chosen += rest[: k - len(chosen)]

    for rank, c in enumerate(chosen):
        c["rank"] = rank + 1
        c["selection_score"] = score(c)
    return {
        "selection_gate": used_gate,
        "strict_gate_pass_count": len(strict),
        "n_dev_pool": len(pool),
        "candidates": chosen,
    }


# --------------------------------------------------------------------------- #
# Summary writer                                                              #
# --------------------------------------------------------------------------- #
def _f(x: float, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "nan"
    return f"{x:.{nd}f}"


def write_summary(
    summary_path: Path,
    meta: dict,
    ckpt_meta: dict,
    ckpt_sha: str,
    test_base: dict,
    ind_stats: dict,
    ctrl_stats: dict,
    agg_test_j1: dict,
    agg_test_j2: dict,
    agg_dev_j2: dict,
    l0_rows: list[dict],
    src_attn_rows: list[dict],
    verdicts: dict,
    dev_sel: dict,
) -> None:
    iso = meta["isolation"]
    single = verdicts["single_g1"]
    v2 = verdicts["g1v2"]

    # ---- data isolation block ----
    iso_lines = [
        "| overlap check | value |",
        "|---|---:|",
        f"| full sequence train↔dev | {iso['full_sequence_overlap']['train_dev']} |",
        f"| full sequence train↔test | {iso['full_sequence_overlap']['train_test']} |",
        f"| full sequence dev↔test | {iso['full_sequence_overlap']['dev_test']} |",
        f"| prefix (first pred_pos) dev vs train | {iso['prefix_overlap_at_first_pred_pos']['dev_vs_train']} |",
        f"| prefix (first pred_pos) test vs train | {iso['prefix_overlap_at_first_pred_pos']['test_vs_train']} |",
        f"| prefix (first pred_pos) dev vs test | {iso['prefix_overlap_at_first_pred_pos']['dev_vs_test']} |",
        f"| prefix (all induction points) dev vs train | {iso['prefix_overlap_all_induction_points']['dev_vs_train']} |",
        f"| prefix (all induction points) test vs train | {iso['prefix_overlap_all_induction_points']['test_vs_train']} |",
        f"| prefix (all induction points) dev vs test | {iso['prefix_overlap_all_induction_points']['dev_vs_test']} |",
    ]
    split_lines = [
        "| split | n | role |",
        "|---|---:|---|",
        f"| train.jsonl | {meta['n_train']} ({meta['n_train_ind']} ind + {meta['n_train_ctrl']} ctrl) | training only (identical seed stream as 60k ckpt) |",
        f"| dev_ind.jsonl | {meta['n_dev_ind']} | development set (front-end case selection only) |",
        f"| test_ind.jsonl | {meta['n_test_ind']} | unseen final test set |",
        f"| control_exhaustive_288.jsonl | {meta['n_control_exhaustive']} | **known local rule exhaustive control (已知局部规则穷举对照), NOT unseen val** |",
    ]

    # ---- baseline table ----
    base_lines = [
        "| subset | n_points | Top-1 | mean target prob |",
        "|---|---:|---:|---:|",
        f"| test_ind overall (j≥1) | {test_base['all']['n']} | {test_base['all']['top1'] * 100:.2f}% | {test_base['all']['mean_prob']:.4f} |",
        f"| test_ind j=1 | {test_base['j1']['n']} | {test_base['j1']['top1'] * 100:.2f}% | {test_base['j1']['mean_prob']:.4f} |",
        f"| test_ind j≥2 | {test_base['j2plus']['n']} | {test_base['j2plus']['top1'] * 100:.2f}% | {test_base['j2plus']['mean_prob']:.4f} |",
        f"| control_exhaustive_288 | {ctrl_stats['baseline']['n']} | {ctrl_stats['baseline']['top1_base'] * 100:.2f}% | {ctrl_stats['baseline']['mean_prob_base']:.4f} |",
    ]

    # ---- original single-head G1 ----
    best = single["best_single_head"]
    single_lines = [
        "| criterion | measured | status |",
        "|---|---|---|",
        (
            f"| Single Layer-1 head: ind signed drop ≥ 40 pp, ctrl mean\\|Δp\\| ≤ 5 pp, "
            f"positive patch rescue | best single: **{best['head']}** — "
            f"ind drop={_f(best['ind_mean_signed_drop_pp'])} pp, "
            f"ctrl mean\\|Δp\\|={_f(best['ctrl_mean_abs_change_pp'])} pp, "
            f"best patch rescue={_f(best['best_patching_mean_rescue_pp'])} pp | "
            f"{'PASS' if single['hero_criterion_pass'] else 'FAIL'} |"
        ),
        (
            f"| Counter-intuitive head: src_attn > median ({_f(single['src_attn_median'], 4)}) "
            f"and ind drop < 5 pp | "
            + (
                f"{single['counter_intuitive_head']['head']} (src_attn={_f(single['counter_intuitive_head']['src_attn'], 4)}, "
                f"drop={_f(single['counter_intuitive_head']['ind_mean_signed_drop_pp'])} pp)"
                if single["counter_intuitive_head"] else "no head found"
            )
            + f" | {'PASS' if single['counter_criterion_pass'] else 'FAIL'} |"
        ),
        f"| **Original single-head G1 overall** | — | **{single['verdict']}** |",
    ]

    # ---- G1-v2 table ----
    v2_lines = ["| # | criterion | measured | threshold | status |", "|---|---|---|---|---|"]
    for c in v2["criteria"]:
        v2_lines.append(
            f"| {c['id']} | {c['criterion']} | {c['measured']} | {c['threshold']} | "
            f"{'PASS' if c['pass'] else 'FAIL'} |"
        )
    v2_lines.append(f"| — | **G1-v2 overall** | — | all four criteria | **{v2['verdict']}** |")

    # ---- single-head full table (8 heads x tracks) ----
    sh_lines = [
        "| L | H | test_ind drop pp | test_ind mean\\|Δp\\| pp | test_ind top1_abl | ctrl drop pp | ctrl mean\\|Δp\\| pp | ctrl frac\\|Δp\\|>5pp | ctrl top1_abl |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for L in range(2):
        for H in range(4):
            k = f"L{L}H{H}"
            si, sc = ind_stats[k], ctrl_stats[k]
            sh_lines.append(
                f"| {L} | {H} | {_f(si['mean_signed_drop_pp'])} | {_f(si['mean_abs_change_pp'])} | "
                f"{_f(si['top1_ablated'] * 100, 2)}% | {_f(sc['mean_signed_drop_pp'])} | "
                f"{_f(sc['mean_abs_change_pp'])} | {_f(sc['frac_gt_5pp'] * 100, 2)}% | "
                f"{_f(sc['top1_ablated'] * 100, 2)}% |"
            )

    # ---- joint ablation table ----
    jt_lines = [
        "| headset | test_ind drop pp | test_ind mean\\|Δp\\| pp | test_ind top1_abl | ctrl drop pp | ctrl mean\\|Δp\\| pp | ctrl frac\\|Δp\\|>5pp | ctrl top1_abl |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in JOINT_ROWS:
        si, sc = ind_stats[key], ctrl_stats[key]
        jt_lines.append(
            f"| {label} | {_f(si['mean_signed_drop_pp'])} | {_f(si['mean_abs_change_pp'])} | "
            f"{_f(si['top1_ablated'] * 100, 2)}% | {_f(sc['mean_signed_drop_pp'])} | "
            f"{_f(sc['mean_abs_change_pp'])} | {_f(sc['frac_gt_5pp'] * 100, 2)}% | "
            f"{_f(sc['top1_ablated'] * 100, 2)}% |"
        )

    # ---- patching tables ----
    def patching_table(agg: dict) -> list[str]:
        lines = [
            "| head group | n | p_clean | p_corrupted | p_patched | rescue (pp) | aggregate recovery | patched top1 | clean top1 | corr top1 | subset n (p_clean−p_corr≥0.10) | subset mean pairwise recovery (uncapped) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for gname, _ in PATCH_GROUPS:
            if gname not in agg:
                continue
            s = agg[gname]
            lines.append(
                f"| {gname} | {s['n']} | {s['mean_prob_clean']:.4f} | "
                f"{s['mean_prob_corrupted']:.4f} | {s['mean_prob_patched']:.4f} | "
                f"{s['mean_rescue_pp']:.2f} | {s['aggregate_recovery_rate'] * 100:.2f}% | "
                f"{s['patched_top1_rate'] * 100:.2f}% | {s['clean_top1_rate'] * 100:.2f}% | "
                f"{s['corrupted_top1_rate'] * 100:.2f}% | {s['subset_n']} | "
                f"{_f(s['subset_mean_recovery'], 3)} |"
            )
        return lines

    pj1_lines = patching_table(agg_test_j1)
    pj2_lines = patching_table(agg_test_j2)
    pdev_lines = patching_table(agg_dev_j2)

    # ---- L0 prev attention ----
    l0_lines = ["| H | mean_prev_tok_attn | n |", "|---:|---:|---:|"]
    for r in l0_rows:
        l0_lines.append(f"| {r['head']} | {r['mean_prev_tok_attn']:.4f} | {r['n']} |")

    # ---- src attention vs ablation ----
    ava_lines = [
        "| L | H | src_attn | test_ind drop pp | ctrl drop pp | ctrl mean\\|Δp\\| pp |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in src_attn_rows:
        L, H = r["layer"], r["head"]
        k = f"L{L}H{H}"
        ava_lines.append(
            f"| {L} | {H} | {r['mean_src_pos_attn']:.4f} | "
            f"{_f(ind_stats[k]['mean_signed_drop_pp'])} | "
            f"{_f(ctrl_stats[k]['mean_signed_drop_pp'])} | "
            f"{_f(ctrl_stats[k]['mean_abs_change_pp'])} |"
        )

    # ---- dev candidates table ----
    dc_lines = [
        "| rank | dev_idx | p_clean | p_zero_L1H3 | p_zero_L1H0 | p_zero_L1H0+L1H3 | p_corr | p_patch_H0+H3 | recovery_H0H3 | top1 clean→H3→both→patch |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in dev_sel["candidates"]:
        dc_lines.append(
            f"| {c['rank']} | {c['dev_idx']} | {c['p_clean']:.4f} | {c['p_zero_L1H3']:.4f} | "
            f"{c['p_zero_L1H0']:.4f} | {c['p_zero_L1H0_L1H3']:.4f} | {c['p_corr']:.4f} | "
            f"{c['p_patch_H0H3']:.4f} | {c['recovery_H0H3']:.3f} | "
            f"{c['top1_clean']}→{c['top1_zero_L1H3']}→{c['top1_zero_L1H0_L1H3']}→{c['top1_patch_H0H3']} |"
        )

    md = f"""# NeuroScalpel Stage-1 Summary — audit-fixed, isolated data, G1-v2 dual-head teaching edition

**checkpoint** = `checkpoints/model.pt` (60k steps, seed=1337, **unchanged / not retrained**)
**checkpoint sha256** = `{ckpt_sha}`
**model** = 2L×4H Decoder-only Transformer, d_model=64, d_ff=128, params={ckpt_meta.get('n_params', '?')}
**vocab** = {meta['vocab_size']}, seq = {meta['seq_min']}..{meta['seq_max']}, gap ∈ [{meta['gap_min']}, {meta['gap_max']}]
**archive** = `reports/archive_v1_leaked/` holds the pre-isolation (leaked val) summary + CSVs.

> **Historical note**: the previous `val.jsonl` used seed+300+i, which exactly
> collided with train induction rows (seed+100+i for i=200..249) — 100% leak.
> All numbers below use the new isolated dev/test/control sets only; the old
> archived numbers are retained for history and are NOT valid evidence.

## Data isolation audit (meta.json)

{chr(10).join(split_lines)}

{chr(10).join(iso_lines)}

* prefix definition: `tokens[:pred_pos + 1]` (inclusive of the prediction row
  token); `first_pred_pos = induction_points[0]['pred_pos']` (j = 1).
* `data/val.jsonl` and `data/pairs_eval.jsonl` are **legacy leaked files**, left
  untouched on disk for evidence but no longer generated or used by any script.

## Baseline — test_ind (unablated, read at pred_pos = target_pos − 1)

{chr(10).join(base_lines)}

## G1 (original single-head criterion) — verdict: {single['verdict']}

{chr(10).join(single_lines)}

**Reason**: {single['reason']}

## G1-v2 (dual-head teaching edition) acceptance table — verdict: {v2['verdict']}

Model induction circuit: main+backup dual heads **L1H0 + L1H3**; local/control
head: **L1H2**.

{chr(10).join(v2_lines)}

### B1. Zero-Head Ablation — all 8 single heads (pre-W_O z_h zeroed, b_O untouched)

{chr(10).join(sh_lines)}

### B2. Ablation — single heads + joint headsets (test_ind copy points vs exhaustive 288 control)

{chr(10).join(jt_lines)}

### C. Activation Patching — test_ind j=1 pairs (n=500)

{chr(10).join(pj1_lines)}

### C. Activation Patching — test_ind j=2 pairs (n=500)

{chr(10).join(pj2_lines)}

### C(dev). Activation Patching — dev_ind j=2 pairs (n=200, dev only; not test stats)

{chr(10).join(pdev_lines)}

### D. Layer 0 — previous-token attention weights (test_ind)

{chr(10).join(l0_lines)}

### E. Source-position attention vs ablation (test_ind; attn[pred_pos, src_b_pos])

{chr(10).join(ava_lines)}

### F. Dev j=2 curated candidates for front-end guided demo

Selection gate: `{dev_sel['selection_gate']}` (strict pass = {dev_sel['strict_gate_pass_count']}/{dev_sel['n_dev_pool']}).
Full details (tokens, positions, all probabilities) are in `reports/dev_case_candidates.json`.

{chr(10).join(dc_lines)}

## Notes

* Single-head G1 is recorded honestly as **{single['verdict']}**: the induction
  circuit is split between L1H0 and L1H3, so no single head alone reaches the
  40 pp induction drop threshold (best single = {best['head']},
  {_f(best['ind_mean_signed_drop_pp'])} pp), and no counter-intuitive head
  (src_attn > median with < 5 pp ablation drop) is found.
* G1-v2 evaluates the dual-head circuit: test_ind Top-1, joint L1H0+L1H3
  ablation (induction signed drop ≥ 40 pp, exhaustive control mean|Δp| ≤ 5 pp),
  and j=1 activation patching aggregate recovery ≥ 50%.
* Control set is the exhaustive 288-sequence enumeration of the known local
  32-cycle rule — explicitly a **known-rule exhaustive control**, not an
  unseen validation set.
* All metrics use explicit FP32 forward (`torch.matmul`, no fused attention),
  pred_pos = target_pos − 1, and z_h pre-W_O patching/ablation.
"""
    summary_path.write_text(md, encoding="utf-8")
    print(f"[summary] wrote {summary_path}")


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/model.pt")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--report-dir", default="reports")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    set_global_seed(args.seed)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    rule = np.array(meta["markov_rule"])

    dev_ind = load_jsonl(data_dir / "dev_ind.jsonl")
    test_ind = load_jsonl(data_dir / "test_ind.jsonl")
    control_rows = load_jsonl(data_dir / "control_exhaustive_288.jsonl")
    pairs_test_j1 = load_jsonl(data_dir / "pairs_test_j1.jsonl")
    pairs_test_j2 = load_jsonl(data_dir / "pairs_test_j2.jsonl")
    pairs_dev_j2 = load_jsonl(data_dir / "pairs_dev_j2.jsonl")
    print(f"[data] dev={len(dev_ind)} test={len(test_ind)} control288={len(control_rows)} "
          f"pairs(test_j1/test_j2/dev_j2)={len(pairs_test_j1)}/{len(pairs_test_j2)}/{len(pairs_dev_j2)}")

    model, ckpt_meta = load_ckpt(args.ckpt)
    n_params = sum(p.numel() for p in model.parameters())
    ckpt_meta["n_params"] = n_params
    print(
        f"[load] ckpt step={ckpt_meta.get('step')} seed={ckpt_meta.get('seed')} "
        f"params={n_params} d_model={model.cfg.d_model} n_layers={model.cfg.n_layers} n_heads={model.cfg.n_heads}"
    )
    sha_path = Path(args.ckpt).parent / "sha256.txt"
    ckpt_sha = sha_path.read_text().strip() if sha_path.exists() else ""
    print(f"[load] checkpoint sha256={ckpt_sha}")

    # ---- 1. Baseline on test_ind ----
    test_base = evaluate_induction_baseline(model, test_ind)
    print(
        f"[baseline test_ind] all: top1={test_base['all']['top1']*100:.2f}% "
        f"mean_prob={test_base['all']['mean_prob']:.4f} | "
        f"j=1: top1={test_base['j1']['top1']*100:.2f}% mean_prob={test_base['j1']['mean_prob']:.4f} | "
        f"j>=2: top1={test_base['j2plus']['top1']*100:.2f}% mean_prob={test_base['j2plus']['mean_prob']:.4f}"
    )

    # ---- 2. Ablation on test_ind copy points + exhaustive 288 control ----
    modes = default_modes(model.cfg.n_layers, model.cfg.n_heads)
    print("[ablation] test_ind copy points ...")
    ind_stats = evaluate_ablation(model, induction_seq_points(test_ind), modes)
    print("[ablation] control_exhaustive_288 ...")
    ctrl_stats = evaluate_ablation(model, control_seq_points(control_rows, rule), modes)
    print(
        f"[ablation] ctrl baseline top1={ctrl_stats['baseline']['top1_base']*100:.2f}% "
        f"mean_prob={ctrl_stats['baseline']['mean_prob_base']:.4f} | "
        f"L1H0+L1H3 ctrl mean|dp|={ctrl_stats['L1H0+L1H3']['mean_abs_change_pp']:.3f}pp "
        f"frac>5pp={ctrl_stats['L1H0+L1H3']['frac_gt_5pp']*100:.2f}%"
    )
    print(
        f"[ablation] test_ind L1H0+L1H3 drop={ind_stats['L1H0+L1H3']['mean_signed_drop_pp']:.2f}pp | "
        f"L1H0={ind_stats['L1H0']['mean_signed_drop_pp']:.2f}pp | "
        f"L1H3={ind_stats['L1H3']['mean_signed_drop_pp']:.2f}pp | "
        f"all8={ind_stats['all8']['mean_signed_drop_pp']:.2f}pp"
    )
    write_zero_head_csv(report_dir / "zero_head_ablation.csv", ind_stats, ctrl_stats)
    write_joint_csv(report_dir / "joint_ablation.csv", ind_stats, ctrl_stats)

    # ---- 3. Activation patching ----
    print("[patching] test_j1 ...")
    rows_j1 = run_activation_patching(model, pairs_test_j1, "test_j1")
    print("[patching] test_j2 ...")
    rows_j2 = run_activation_patching(model, pairs_test_j2, "test_j2")
    print("[patching] dev_j2 ...")
    rows_dev = run_activation_patching(model, pairs_dev_j2, "dev_j2")
    all_patch_rows = rows_j1 + rows_j2 + rows_dev
    write_patching_csv(report_dir / "activation_patching.csv", all_patch_rows)

    agg_test_j1 = aggregate_patching(rows_j1)
    agg_test_j2 = aggregate_patching(rows_j2)
    agg_dev_j2 = aggregate_patching(rows_dev)
    for tag, agg in (("test_j1", agg_test_j1), ("test_j2", agg_test_j2), ("dev_j2", agg_dev_j2)):
        s = agg["H0+H3"]
        print(
            f"[patching {tag}] H0+H3 p_clean={s['mean_prob_clean']:.4f} "
            f"p_corr={s['mean_prob_corrupted']:.4f} p_patch={s['mean_prob_patched']:.4f} "
            f"rescue={s['mean_rescue_pp']:.2f}pp agg_recovery={s['aggregate_recovery_rate']*100:.2f}% "
            f"patched_top1={s['patched_top1_rate']*100:.2f}% subset_n={s['subset_n']} "
            f"subset_mean_rec={_f(s['subset_mean_recovery'],3)}"
        )

    # ---- 4. Aux attention ----
    print("[aux] L0 prev-token attention on test_ind ...")
    l0_rows = l0_previous_token_attention(model, test_ind)
    print("[aux] source-position attention on test_ind ...")
    src_attn_rows = induction_src_position_attention(model, test_ind)

    # ---- 5. Verdicts ----
    verdicts = compute_verdicts(
        test_base, ind_stats, ctrl_stats, agg_test_j1, agg_test_j2, src_attn_rows,
    )
    print(f"[G1 single-head] {verdicts['single_g1']['verdict']} | best={verdicts['single_g1']['best_single_head']['head']} "
          f"ind_drop={verdicts['single_g1']['best_single_head']['ind_mean_signed_drop_pp']:.2f}pp")
    print(f"[G1-v2] {verdicts['g1v2']['verdict']} | " + " ; ".join(
        f"{c['id']}={'PASS' if c['pass'] else 'FAIL'} ({c['measured']})" for c in verdicts["g1v2"]["criteria"]
    ))

    # ---- 6. Dev candidate selection ----
    print("[dev] building dev j=2 case pool ...")
    dev_pool = build_dev_case_pool(model, pairs_dev_j2)
    dev_sel = select_dev_cases(dev_pool, k=5)
    print(
        f"[dev] selection gate={dev_sel['selection_gate']} strict_pass={dev_sel['strict_gate_pass_count']}/{dev_sel['n_dev_pool']} "
        f"chosen={len(dev_sel['candidates'])}"
    )
    for c in dev_sel["candidates"]:
        print(
            f"  rank {c['rank']}: dev_idx={c['dev_idx']} p_clean={c['p_clean']:.3f} "
            f"p_zH3={c['p_zero_L1H3']:.3f} p_zBoth={c['p_zero_L1H0_L1H3']:.3f} "
            f"p_corr={c['p_corr']:.3f} p_patch={c['p_patch_H0H3']:.3f} rec={c['recovery_H0H3']:.3f}"
        )
    # JSON serializable copy
    dev_json = {
        "selection_gate": dev_sel["selection_gate"],
        "strict_gate_pass_count": int(dev_sel["strict_gate_pass_count"]),
        "n_dev_pool": int(dev_sel["n_dev_pool"]),
        "criteria_description": (
            "clean prediction clear (clean_top1=1, p_clean>=0.80); "
            "pruning L1H3 significantly lowers target prob (drop>=0.15); "
            "pruning L1H0 on top of L1H3 collapses (p_zero_both<=0.10, "
            "further drop>=0.15); patching clean z_h of H0+H3 into corrupted "
            "at pred_pos strongly rescues (p_patch>=0.50, recovery>=0.50)."
        ),
        "candidates": [
            {
                "rank": int(c["rank"]),
                "dev_idx": int(c["dev_idx"]),
                "j": int(c["j"]),
                "pred_pos": int(c["pred_pos"]),
                "target_pos": int(c["target_pos"]),
                "target_tok": int(c["target_tok"]),
                "src_a_pos": int(c["src_a_pos"]),
                "src_b_pos": int(c["src_b_pos"]),
                "src_a_tok": int(c["src_a_tok"]),
                "src_b_tok": int(c["src_b_tok"]),
                "corrupted_tok": int(c["corrupted_tok"]),
                "tokens_clean": c["tokens_clean"],
                "tokens_corrupted": c["tokens_corrupted"],
                "metrics": {
                    "p_clean": float(c["p_clean"]),
                    "p_zero_L1H0": float(c["p_zero_L1H0"]),
                    "p_zero_L1H3": float(c["p_zero_L1H3"]),
                    "p_zero_L1H0_L1H3": float(c["p_zero_L1H0_L1H3"]),
                    "p_corr": float(c["p_corr"]),
                    "p_patch_H0": float(c["p_patch_H0"]),
                    "p_patch_H3": float(c["p_patch_H3"]),
                    "p_patch_H0H3": float(c["p_patch_H0H3"]),
                    "top1_clean": int(c["top1_clean"]),
                    "top1_zero_L1H0": int(c["top1_zero_L1H0"]),
                    "top1_zero_L1H3": int(c["top1_zero_L1H3"]),
                    "top1_zero_L1H0_L1H3": int(c["top1_zero_L1H0_L1H3"]),
                    "top1_corr": int(c["top1_corr"]),
                    "top1_patch_H0H3": int(c["top1_patch_H0H3"]),
                    "recovery_H0H3": float(c["recovery_H0H3"]),
                },
                "selection_score": float(c["selection_score"]),
            }
            for c in dev_sel["candidates"]
        ],
    }
    (report_dir / "dev_case_candidates.json").write_text(
        json.dumps(dev_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ---- 7. g1_selection.json ----
    g1_json = {
        "checkpoint_sha256": ckpt_sha,
        "single_g1": verdicts["single_g1"],
        "g1v2": verdicts["g1v2"],
        "test_ind_baseline": test_base,
        "control_288_baseline": ctrl_stats["baseline"],
        "patching_test_j1": agg_test_j1,
        "patching_test_j2": agg_test_j2,
    }
    (report_dir / "g1_selection.json").write_text(
        json.dumps(g1_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ---- 8. Summary ----
    write_summary(
        report_dir / "summary.md", meta, ckpt_meta, ckpt_sha, test_base,
        ind_stats, ctrl_stats, agg_test_j1, agg_test_j2, agg_dev_j2,
        l0_rows, src_attn_rows, verdicts, dev_sel,
    )


if __name__ == "__main__":
    main()
