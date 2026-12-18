# Specimen II — Clock Math ((a + b) mod 23) Probe Summary (train/dev ONLY)

- run: `1L_lr2e-3_wd1.0`  |  checkpoint dir: `checkpoints\clock_math\1L_lr2e-3_wd1.0`
- params: 38240  |  locked_test touched: **False**
- metric convention: all-32 softmax / Top-1 (no masking; prediction outside 0..22 = wrong); group-equal-weight accuracy; legal prob = sum(p[0..22]).

## Recommended tier: **A**

A-tier PASS: an early/late snapshot pair satisfies all A-tier dev conditions (train ≥95% both, early dev ≤60%, late dev ≥85%, gap ≥25pp, ≥12 dev wrong→right same-direction problems, ≥2 train problems correct in both). Recommend freezing with A-tier framing.

## Run history comparison (fallback probe configs, train/dev only)

| run | lr | wd | layers | steps | max dev group acc | @step | final dev group acc | current report |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `1L_lr1e-3_wd1.0` | 0.001 | 1 | 1 | 40000 | 2.73% | 0 | 0.00% | no |
| `1L_lr2e-3_wd1.0` | 0.002 | 1 | 1 | 40000 | 100.00% | 8400 | 94.55% | YES |

## Key curve table (train/dev only)

| step | train group acc | train legal prob | dev group acc | dev legal prob | dev loss | snapshot sha256 (short) |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 2.11% | 0.6901 | 2.73% | 0.6920 | 4.0371 | `ecc379fffb2fd72d…` |
| 100 | 100.00% | 0.9973 | 0.00% | 0.9696 | 6.2232 | `c8856a14e11cf218…` |
| 200 | 100.00% | 0.9981 | 0.00% | 0.9745 | 6.3078 | `e92796ca4ce46b10…` |
| 400 | 100.00% | 0.9994 | 0.00% | 0.9761 | 6.1669 | `f130a4ced80fbfd7…` |
| 800 | 100.00% | 0.9988 | 0.00% | 0.9793 | 5.5536 | `b74aca4e5eac233a…` |
| 1200 | 100.00% | 0.9988 | 1.82% | 0.9834 | 5.2880 | `d5195821e8db8f08…` |
| 2000 | 100.00% | 0.9994 | 1.82% | 0.9933 | 5.3086 | `91ec11b864d47b8e…` |
| 3000 | 100.00% | 0.9993 | 9.09% | 0.9926 | 3.3297 | `ab45cb8d2a807dd2…` |
| 5000 | 100.00% | 0.9999 | 32.73% | 0.9970 | 2.2212 | `6e3801b8d3f91edb…` |
| 8000 | 100.00% | 0.9994 | 78.18% | 0.9967 | 0.5525 | `69481295fc3280ea…` |
| 12000 | 100.00% | 0.9994 | 100.00% | 0.9982 | 0.0885 | `6a204703f51ff81a…` |
| 20000 | 51.81% | 0.9966 | 47.27% | 0.9962 | 1.8294 | `ba48ffcb9210dba4…` |
| 30000 | 100.00% | 0.9993 | 100.00% | 0.9985 | 0.0842 | `1158f6ed1cd8baaa…` |
| 40000 | 100.00% | 0.9995 | 94.55% | 0.9983 | 0.2589 | `a06f07a2585fb7a7…` |

## A-tier dev conditions

- status: **PASS**  (accuracy/gap-qualified pairs = 24, all-conditions-met pairs = 24)
- best candidate: early step **100** / late step **30000**

| item | early | late |
|---|---:|---:|
| step | 100 | 30000 |
| snapshot sha256 | `c8856a14e11cf2187395485fed80098d2d7e5ad6b3b01c6a13a2b3ce653b6838` | `1158f6ed1cd8baaa219f110e875f5e00b99a70664c350701bd2d22b451c1800c` |
| train group acc | 100.00% | 100.00% |
| dev group acc | 0.00% | 100.00% |
| dev gap | — | **100.0 pp** |
| dev legal prob sum(p[0..22]) | 0.9696 | 0.9985 |
| train legal prob sum(p[0..22]) | 0.9973 | 0.9993 |

- dev ordered '早错晚对' same-direction problems: **106** (threshold ≥12)
- dev groups not-fully-right early → fully-right late: **55**
- train ordered problems correct in both versions: **319** (threshold ≥2)
- conditions: `{"train_ge_95_both": true, "early_dev_le_60": true, "late_dev_ge_85": true, "dev_gap_ge_25pp": true, "dev_wrong_to_right_ordered_ge_12": true, "train_both_correct_ge_2": true}`

## B-tier dev conditions (order-swap sensitivity, single snapshot)

- status: **FAIL**  (snapshots meeting B = 0)

| step | dev group acc | eligible non-diag groups | changed after swap | unchanged after swap | meets B |
|---:|---:|---:|---:|---:|:---:|
| 0 | 2.73% | 3 | 3 | 0 | no |
| 100 | 0.00% | 0 | 0 | 0 | no |
| 200 | 0.00% | 0 | 0 | 0 | no |
| 400 | 0.00% | 0 | 0 | 0 | no |
| 800 | 0.00% | 0 | 0 | 0 | no |
| 1200 | 1.82% | 1 | 0 | 1 | no |
| 2000 | 1.82% | 1 | 0 | 1 | no |
| 3000 | 9.09% | 5 | 0 | 5 | no |
| 5000 | 32.73% | 18 | 0 | 18 | no |
| 8000 | 78.18% | 43 | 0 | 43 | no |
| 12000 | 100.00% | 51 | 0 | 51 | no |
| 20000 | 47.27% | 25 | 0 | 25 | no |
| 30000 | 100.00% | 51 | 0 | 51 | no |
| 40000 | 94.55% | 49 | 0 | 49 | no |

## 4-head zero ablation at late candidate snapshot (step 30000)

- snapshot sha256: `1158f6ed1cd8baaa219f110e875f5e00b99a70664c350701bd2d22b451c1800c`
- baseline: train group acc 100.00%, dev group acc 100.00%

| zeroed head | train group acc | Δ train (pp) | dev group acc | Δ dev (pp) | dev legal prob | dev errors | new dev errors | fixed dev errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L0H0 | 44.58% | -55.42 | 30.91% | -69.09 | 0.9951 | 72 | 72 | 0 |
| L0H1 | 34.94% | -65.06 | 16.36% | -83.64 | 0.9952 | 88 | 88 | 0 |
| L0H2 | 51.81% | -48.19 | 32.73% | -67.27 | 0.9953 | 70 | 70 | 0 |
| L0H3 | 50.60% | -49.40 | 36.36% | -63.64 | 0.9945 | 66 | 66 | 0 |

### Error-set pattern distinctness

- distinct error signatures across 4 heads: **4**
- mean pairwise Jaccard (dev): 0.5255  |  (train): 0.3583
- dev unique-to-head errors: `{"L0H0": 0, "L0H1": 4, "L0H2": 4, "L0H3": 0}`
- train unique-to-head errors: `{"L0H0": 12, "L0H1": 14, "L0H2": 16, "L0H3": 12}`
- distinct error patterns: **True**  → 4-switch free research: **recommended**

Pairwise Jaccard (dev errors): `{"L0H0_vs_L0H1": {"intersection": 62, "union": 98, "jaccard": 0.6327}, "L0H0_vs_L0H2": {"intersection": 50, "union": 92, "jaccard": 0.5435}, "L0H0_vs_L0H3": {"intersection": 46, "union": 92, "jaccard": 0.5}, "L0H1_vs_L0H2": {"intersection": 56, "union": 102, "jaccard": 0.549}, "L0H1_vs_L0H3": {"intersection": 54, "union": 100, "jaccard": 0.54}, "L0H2_vs_L0H3": {"intersection": 38, "union": 98, "jaccard": 0.3878}}`

Pairwise Jaccard (train errors): `{"L0H0_vs_L0H1": {"intersection": 119, "union": 263, "jaccard": 0.4525}, "L0H0_vs_L0H2": {"intersection": 86, "union": 241, "jaccard": 0.3568}, "L0H0_vs_L0H3": {"intersection": 82, "union": 250, "jaccard": 0.328}, "L0H1_vs_L0H2": {"intersection": 98, "union": 257, "jaccard": 0.3813}, "L0H1_vs_L0H3": {"intersection": 104, "union": 256, "jaccard": 0.4062}, "L0H2_vs_L0H3": {"intersection": 56, "union": 249, "jaccard": 0.2249}}`
