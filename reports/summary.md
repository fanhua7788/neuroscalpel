# NeuroScalpel Stage-1 Summary — audit-fixed, isolated data, G1-v2 dual-head teaching edition

**checkpoint** = `checkpoints/model.pt` (60k steps, seed=1337, **unchanged / not retrained**)
**checkpoint sha256** = `c6ca0e2d31c066ba1b8400a4f69ba0069a3898eb356512aadb30800552c6c7e1`
**model** = 2L×4H Decoder-only Transformer, d_model=64, d_ff=128, params=73504
**vocab** = 32, seq = 24..32, gap ∈ [1, 6]
**archive** = `reports/archive_v1_leaked/` holds the pre-isolation (leaked val) summary + CSVs.

> **Historical note**: the previous `val.jsonl` used seed+300+i, which exactly
> collided with train induction rows (seed+100+i for i=200..249) — 100% leak.
> All numbers below use the new isolated dev/test/control sets only; the old
> archived numbers are retained for history and are NOT valid evidence.

## Data isolation audit (meta.json)

| split | n | role |
|---|---:|---|
| train.jsonl | 20000 (16000 ind + 4000 ctrl) | training only (identical seed stream as 60k ckpt) |
| dev_ind.jsonl | 200 | development set (front-end case selection only) |
| test_ind.jsonl | 500 | unseen final test set |
| control_exhaustive_288.jsonl | 288 | **known local rule exhaustive control (已知局部规则穷举对照), NOT unseen val** |

| overlap check | value |
|---|---:|
| full sequence train↔dev | 0 |
| full sequence train↔test | 0 |
| full sequence dev↔test | 0 |
| prefix (first pred_pos) dev vs train | 0 |
| prefix (first pred_pos) test vs train | 0 |
| prefix (first pred_pos) dev vs test | 0 |
| prefix (all induction points) dev vs train | 0 |
| prefix (all induction points) test vs train | 0 |
| prefix (all induction points) dev vs test | 0 |

* prefix definition: `tokens[:pred_pos + 1]` (inclusive of the prediction row
  token); `first_pred_pos = induction_points[0]['pred_pos']` (j = 1).
* `data/val.jsonl` and `data/pairs_eval.jsonl` are **legacy leaked files**, left
  untouched on disk for evidence but no longer generated or used by any script.

## Baseline — test_ind (unablated, read at pred_pos = target_pos − 1)

| subset | n_points | Top-1 | mean target prob |
|---|---:|---:|---:|
| test_ind overall (j≥1) | 2732 | 94.55% | 0.7389 |
| test_ind j=1 | 500 | 83.80% | 0.4004 |
| test_ind j≥2 | 2232 | 96.95% | 0.8147 |
| control_exhaustive_288 | 7776 | 100.00% | 0.9678 |

## G1 (original single-head criterion) — verdict: FAIL

| criterion | measured | status |
|---|---|---|
| Single Layer-1 head: ind signed drop ≥ 40 pp, ctrl mean\|Δp\| ≤ 5 pp, positive patch rescue | best single: **L1H3** — ind drop=35.89 pp, ctrl mean\|Δp\|=1.52 pp, best patch rescue=18.50 pp | FAIL |
| Counter-intuitive head: src_attn > median (0.0044) and ind drop < 5 pp | no head found | FAIL |
| **Original single-head G1 overall** | — | **FAIL** |

**Reason**: No single Layer-1 head meets the hero criterion (induction signed drop ≥ 40 pp, control mean|Δp| ≤ 5 pp, positive patching rescue); best single head is L1H3 with induction drop 35.89 pp. The induction circuit is split across the main+backup pair L1H0 and L1H3 (see G1-v2). No counter-intuitive head (src_attn > median with induction ablation drop < 5 pp) is found.

## G1-v2 (dual-head teaching edition) acceptance table — verdict: PASS

Model induction circuit: main+backup dual heads **L1H0 + L1H3**; local/control
head: **L1H2**.

| # | criterion | measured | threshold | status |
|---|---|---|---|---|
| V2-1 | test_ind 全体复制点 Top-1 ≥ 90% | 94.55% | ≥ 90% | PASS |
| V2-2 | test_ind 诱导复制点：联合消融 L1H0+L1H3 平均有符号跌幅 ≥ 40 pp | 63.80 pp | ≥ 40 pp | PASS |
| V2-3 | 穷举 288 对照：L1H0+L1H3 消融平均绝对概率变化 mean(|Δp|) ≤ 5 pp | 1.722 pp (|Δp|>5pp: 7.28%) | ≤ 5 pp | PASS |
| V2-4 | 激活移植 j=1：H0+H3 汇总恢复率 Σ(p_patch−p_corr)/Σ(p_clean−p_corr) ≥ 50% | 72.55% | ≥ 50% | PASS |
| — | **G1-v2 overall** | — | all four criteria | **PASS** |

### B1. Zero-Head Ablation — all 8 single heads (pre-W_O z_h zeroed, b_O untouched)

| L | H | test_ind drop pp | test_ind mean\|Δp\| pp | test_ind top1_abl | ctrl drop pp | ctrl mean\|Δp\| pp | ctrl frac\|Δp\|>5pp | ctrl top1_abl |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 69.59 | 69.78 | 7.94% | 87.70 | 87.79 | 96.90% | 16.51% |
| 0 | 1 | 17.48 | 21.90 | 84.74% | 22.39 | 22.71 | 38.30% | 83.59% |
| 0 | 2 | 64.79 | 65.08 | 15.67% | 57.25 | 57.40 | 72.53% | 47.52% |
| 0 | 3 | 4.47 | 12.72 | 92.46% | 2.35 | 2.57 | 7.66% | 98.57% |
| 1 | 0 | 22.26 | 24.98 | 80.12% | -0.08 | 0.66 | 5.30% | 99.88% |
| 1 | 1 | 14.11 | 23.02 | 93.96% | 5.82 | 5.86 | 15.95% | 99.78% |
| 1 | 2 | 9.38 | 17.12 | 89.13% | 38.45 | 38.51 | 59.98% | 73.35% |
| 1 | 3 | 35.89 | 36.85 | 67.42% | 1.23 | 1.52 | 4.96% | 99.61% |

### B2. Ablation — single heads + joint headsets (test_ind copy points vs exhaustive 288 control)

| headset | test_ind drop pp | test_ind mean\|Δp\| pp | test_ind top1_abl | ctrl drop pp | ctrl mean\|Δp\| pp | ctrl frac\|Δp\|>5pp | ctrl top1_abl |
|---|---:|---:|---:|---:|---:|---:|---:|
| L1H0 | 22.26 | 24.98 | 80.12% | -0.08 | 0.66 | 5.30% | 99.88% |
| L1H3 | 35.89 | 36.85 | 67.42% | 1.23 | 1.52 | 4.96% | 99.61% |
| L1H0+L1H3 | 63.80 | 64.10 | 17.50% | 0.92 | 1.72 | 7.28% | 99.73% |
| L1H2 | 9.38 | 17.12 | 89.13% | 38.45 | 38.51 | 59.98% | 73.35% |
| L1H0+L1H2+L1H3 | 70.74 | 70.93 | 3.07% | 47.11 | 47.33 | 66.89% | 61.95% |
| all8 | 70.77 | 70.85 | 2.42% | 94.06 | 94.06 | 100.00% | 1.35% |

### C. Activation Patching — test_ind j=1 pairs (n=500)

| head group | n | p_clean | p_corrupted | p_patched | rescue (pp) | aggregate recovery | patched top1 | clean top1 | corr top1 | subset n (p_clean−p_corr≥0.10) | subset mean pairwise recovery (uncapped) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H0 | 500 | 0.4004 | 0.0225 | 0.0714 | 4.89 | 12.95% | 14.00% | 83.80% | 1.00% | 389 | 0.139 |
| H3 | 500 | 0.4004 | 0.0225 | 0.0959 | 7.35 | 19.44% | 20.80% | 83.80% | 1.00% | 389 | 0.199 |
| H0+H3 | 500 | 0.4004 | 0.0225 | 0.2967 | 27.42 | 72.55% | 73.60% | 83.80% | 1.00% | 389 | 0.741 |
| H0+H2+H3 | 500 | 0.4004 | 0.0225 | 0.4028 | 38.04 | 100.65% | 84.00% | 83.80% | 1.00% | 389 | 1.009 |

### C. Activation Patching — test_ind j=2 pairs (n=500)

| head group | n | p_clean | p_corrupted | p_patched | rescue (pp) | aggregate recovery | patched top1 | clean top1 | corr top1 | subset n (p_clean−p_corr≥0.10) | subset mean pairwise recovery (uncapped) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H0 | 500 | 0.8333 | 0.0052 | 0.0917 | 8.64 | 10.44% | 11.60% | 97.00% | 0.00% | 486 | 0.105 |
| H3 | 500 | 0.8333 | 0.0052 | 0.1902 | 18.50 | 22.34% | 27.20% | 97.00% | 0.00% | 486 | 0.217 |
| H0+H3 | 500 | 0.8333 | 0.0052 | 0.6971 | 69.19 | 83.55% | 90.60% | 97.00% | 0.00% | 486 | 0.828 |
| H0+H2+H3 | 500 | 0.8333 | 0.0052 | 0.8346 | 82.94 | 100.16% | 97.00% | 97.00% | 0.00% | 486 | 1.003 |

### C(dev). Activation Patching — dev_ind j=2 pairs (n=200, dev only; not test stats)

| head group | n | p_clean | p_corrupted | p_patched | rescue (pp) | aggregate recovery | patched top1 | clean top1 | corr top1 | subset n (p_clean−p_corr≥0.10) | subset mean pairwise recovery (uncapped) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H0 | 200 | 0.8565 | 0.0098 | 0.0993 | 8.94 | 10.56% | 11.50% | 99.50% | 0.50% | 197 | 0.106 |
| H3 | 200 | 0.8565 | 0.0098 | 0.1973 | 18.75 | 22.14% | 32.50% | 99.50% | 0.50% | 197 | 0.214 |
| H0+H3 | 200 | 0.8565 | 0.0098 | 0.6951 | 68.52 | 80.93% | 93.00% | 99.50% | 0.50% | 197 | 0.804 |
| H0+H2+H3 | 200 | 0.8565 | 0.0098 | 0.8573 | 84.75 | 100.09% | 99.50% | 99.50% | 0.50% | 197 | 1.001 |

### D. Layer 0 — previous-token attention weights (test_ind)

| H | mean_prev_tok_attn | n |
|---:|---:|---:|
| 0 | 0.9508 | 13451 |
| 1 | 0.2147 | 13451 |
| 2 | 0.0350 | 13451 |
| 3 | 0.1485 | 13451 |

### E. Source-position attention vs ablation (test_ind; attn[pred_pos, src_b_pos])

| L | H | src_attn | test_ind drop pp | ctrl drop pp | ctrl mean\|Δp\| pp |
|---|---|---:|---:|---:|---:|
| 0 | 0 | 0.0004 | 69.59 | 87.70 | 87.79 |
| 0 | 1 | 0.0039 | 17.48 | 22.39 | 22.71 |
| 0 | 2 | 0.0003 | 64.79 | 57.25 | 57.40 |
| 0 | 3 | 0.0049 | 4.47 | 2.35 | 2.57 |
| 1 | 0 | 0.8932 | 22.26 | -0.08 | 0.66 |
| 1 | 1 | 0.0004 | 14.11 | 5.82 | 5.86 |
| 1 | 2 | 0.8077 | 9.38 | 38.45 | 38.51 |
| 1 | 3 | 0.9137 | 35.89 | 1.23 | 1.52 |

### F. Dev j=2 curated candidates for front-end guided demo

Selection gate: `strict` (strict pass = 47/200).
Full details (tokens, positions, all probabilities) are in `reports/dev_case_candidates.json`.

| rank | dev_idx | p_clean | p_zero_L1H3 | p_zero_L1H0 | p_zero_L1H0+L1H3 | p_corr | p_patch_H0+H3 | recovery_H0H3 | top1 clean→H3→both→patch |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 43 | 0.9963 | 0.3555 | 0.9836 | 0.0001 | 0.0006 | 0.9992 | 1.003 | 1→0→0→1 |
| 2 | 96 | 0.9961 | 0.5957 | 0.8003 | 0.0018 | 0.0005 | 0.9947 | 0.999 | 1→1→0→1 |
| 3 | 86 | 0.9895 | 0.6501 | 0.8101 | 0.0023 | 0.0001 | 0.9985 | 1.009 | 1→1→0→1 |
| 4 | 144 | 0.9968 | 0.1935 | 0.0832 | 0.0012 | 0.0019 | 0.9835 | 0.987 | 1→0→0→1 |
| 5 | 77 | 0.9994 | 0.8085 | 0.8962 | 0.0165 | 0.0000 | 0.9914 | 0.992 | 1→1→0→1 |

## Notes

* Single-head G1 is recorded honestly as **FAIL**: the induction
  circuit is split between L1H0 and L1H3, so no single head alone reaches the
  40 pp induction drop threshold (best single = L1H3,
  35.89 pp), and no counter-intuitive head
  (src_attn > median with < 5 pp ablation drop) is found.
* G1-v2 evaluates the dual-head circuit: test_ind Top-1, joint L1H0+L1H3
  ablation (induction signed drop ≥ 40 pp, exhaustive control mean|Δp| ≤ 5 pp),
  and j=1 activation patching aggregate recovery ≥ 50%.
* Control set is the exhaustive 288-sequence enumeration of the known local
  32-cycle rule — explicitly a **known-rule exhaustive control**, not an
  unseen validation set.
* All metrics use explicit FP32 forward (`torch.matmul`, no fused attention),
  pred_pos = target_pos − 1, and z_h pre-W_O patching/ablation.
