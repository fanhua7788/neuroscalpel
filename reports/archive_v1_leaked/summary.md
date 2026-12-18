# NeuroScalpel Stage-1 Summary (audit-fixed)

**seed** = 1337
**vocab_size** = 32
**seq range** = 24..32   (gap ∈ [1, 6])
**train** = 20000  (induction ratio = 0.8)
**val**   = 50 induction + 50 control
**model** = 2L×4H Decoder-only Transformer, d_model=64, d_ff=128, params=73504
**checkpoint sha256** = c6ca0e2d31c066ba1b8400a4f69ba0069a3898eb356512aadb30800552c6c7e1

## Baseline target probability (unablated, read at pred_pos = target_pos - 1)

**baseline_prob_mean (induction)** = 0.8059  (n=273, ≥85%: FAIL)
**baseline_prob_mean (control)**   = 0.9681  (n=1354, ≥85%: PASS)

| track | baseline_prob_mean | n_points | ≥85% |
|-------|-------------------:|---------:|------|
| induction | 0.8059 | 273 | FAIL |
| control   | 0.9681 | 1354 | PASS |

## G1 gate

| criterion | value | status |
|-----------|-------|--------|
| Layer-1 hero-head: ind drop ≥ 40pp, ctrl drop ≤ 5pp, positive rescue | **NOT FOUND** | FAIL |
| Counter-intuitive head: high src-attn, ablation drop < 5pp | **NOT FOUND** | FAIL |

## Zero-Head Ablation (drop = keep − ablated; pre-W_O z_h zeroed, b_O untouched)

| L | H | ind_drop_pp | ind_logit_drop | ctrl_drop_pp | ctrl_logit_drop |
|---|---|------------:|---------------:|-------------:|----------------:|
| 0 | 0 |       75.99 |          5.238 |        87.46 |          11.569 |
| 0 | 1 |       23.11 |          1.390 |        23.49 |           4.177 |
| 0 | 2 |       70.49 |          4.775 |        57.08 |           7.918 |
| 0 | 3 |        7.58 |          0.536 |         2.27 |           0.839 |
| 1 | 0 |       26.38 |          1.491 |         0.03 |           0.152 |
| 1 | 1 |       17.39 |          1.248 |         6.07 |           1.463 |
| 1 | 2 |        8.69 |          0.602 |        38.80 |           6.750 |
| 1 | 3 |       38.83 |          2.376 |         1.00 |           0.759 |

## Activation Patching (clean z_h at pred_pos → corrupted at same pred_pos)

| L | H | mean_rescue_pp | mean_recovery_rate | max_recovery_rate | mean_prob_clean | mean_prob_corrupted | mean_prob_patched |
|---|---|--------------:|-------------------:|------------------:|----------------:|--------------------:|------------------:|
| 0 | 0 |         -0.00 |              0.000 |             0.001 |          0.5291 |              0.0179 |            0.0179 |
| 0 | 1 |         -0.00 |             -0.000 |             0.005 |          0.5291 |              0.0179 |            0.0178 |
| 0 | 2 |         -0.00 |              0.000 |             0.001 |          0.5291 |              0.0179 |            0.0179 |
| 0 | 3 |         -0.00 |             -0.001 |             0.008 |          0.5291 |              0.0179 |            0.0179 |
| 1 | 0 |          6.17 |              0.129 |             0.807 |          0.5291 |              0.0179 |            0.0796 |
| 1 | 1 |         -0.02 |             -0.001 |             0.002 |          0.5291 |              0.0179 |            0.0177 |
| 1 | 2 |          1.30 |              0.029 |             0.227 |          0.5291 |              0.0179 |            0.0309 |
| 1 | 3 |         12.76 |              0.260 |             1.473 |          0.5291 |              0.0179 |            0.1454 |

## Layer 0 — previous-token attention weights

| H | mean_prev_tok_attn | n |
|---|--------------------:|---:|
| 0 |              0.9442 | 2710 |
| 1 |              0.2570 | 2710 |
| 2 |              0.0664 | 2710 |
| 3 |              0.1450 | 2710 |

## Source-position attention vs ablation (induction; attn[pred_pos, src_b_pos])

| L | H | src_attn | ind_drop_pp | ctrl_drop_pp |
|---|---|---------:|------------:|-------------:|
| 0 | 0 |   0.0002 |       75.99 |        87.46 |
| 0 | 1 |   0.0063 |       23.11 |        23.49 |
| 0 | 2 |   0.0003 |       70.49 |        57.08 |
| 0 | 3 |   0.0086 |        7.58 |         2.27 |
| 1 | 0 |   0.9224 |       26.38 |         0.03 |
| 1 | 1 |   0.0003 |       17.39 |         6.07 |
| 1 | 2 |   0.8142 |        8.69 |        38.80 |
| 1 | 3 |   0.9589 |       38.83 |         1.00 |

## Notes


