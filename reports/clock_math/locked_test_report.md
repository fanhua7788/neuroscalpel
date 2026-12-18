# Specimen II — Clock Math ((a + b) mod 23) One-Time Sealed Locked-Test Report

- generated_at_utc: `2026-12-16T14:40:22.767258+00:00`
- freeze manifest: `reports/clock_math/freeze_manifest.json` (sha256 `506de31ebc87d9976d2d1a3f21e3106e3e5814e7c26844d4e538d95dbf432104`)
- locked_test: `data/clock_math/locked_test.jsonl` sha256 `292f74b51c4c49d56c77cc513b20484d8092b22696dc3a5856c6e4a363594e52` (55 groups / 104 ordered)
- metric convention: all-32 softmax/Top-1 (no mask; outside 0..22 = wrong); group-equal-weight accuracy; legal prob = sum(p[0..22]).

## A-tier final locked-test verdict: **PASS**

- preset thresholds (recorded before evaluation): late group acc ≥ 80% AND late − early ≥ 20 pp
- late check: 100.00% ≥ 80% → **PASS**
- gap check: +87.27 pp ≥ 20 pp → **PASS**

## Registered snapshots on locked_test

| snapshot | step | checkpoint sha256 | group-equal acc | ordered acc | legal prob sum(p[0..22]) | ordered correct |
|---|---:|---|---:|---:|---:|---:|
| early | 5000 | `6e3801b8d3f91edb674ff1184be56c8c128959d77f56ca0cb6be40aff158874a` | 12.73% | 12.50% | 0.996943 | 13/104 |
| late | 30000 | `1158f6ed1cd8baaa219f110e875f5e00b99a70664c350701bd2d22b451c1800c` | 100.00% | 100.00% | 0.998202 | 104/104 |

- late − early group acc gap: **+87.27 pp**
- late − early ordered acc gap: **+87.50 pp**
- late − early legal prob sum gap: +0.001259

## Archival observation — step 30000 single-head zero ablation on locked_test

> Observation only; no model selection or snapshot change follows from this table.

| zeroed head | group-equal acc | Δ group (pp) | ordered acc | Δ ordered (pp) | legal prob sum(p[0..22]) |
|---|---:|---:|---:|---:|---:|
| L0H0 | 18.18% | -81.82 | 19.23% | -80.77 | 0.995186 |
| L0H1 | 21.82% | -78.18 | 22.12% | -77.88 | 0.995516 |
| L0H2 | 32.73% | -67.27 | 32.69% | -67.31 | 0.994698 |
| L0H3 | 29.09% | -70.91 | 28.85% | -71.15 | 0.994692 |
