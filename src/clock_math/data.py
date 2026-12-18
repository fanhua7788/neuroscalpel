"""
Specimen II — Clock Math (a + b) mod 23 dataset with swap-equivalence zero-cross split.

Vocab (reuses the 32-token vocab):
    0..22  clock digits
    23     '=' symbol (fixed as the 3rd / final input token)
    24..31 unused

Input sequence is fixed length T = 3: [a, b, 23]; target y = (a + b) % 23 is
read from logits at pos = 2.

All 23 x 23 = 529 ordered problems are grouped into 276 unordered swap
equivalence classes {a, b}:
    * 23 diagonal groups (a, a)             -> 1 ordered problem each
    * 253 non-diagonal groups {(a,b),(b,a)} -> 2 ordered problems each

A single fixed RNG stream (seed = 2026) deterministically partitions the 276
groups into train=166 / dev=55 / locked_test=55 groups (both directions of a
non-diagonal group ALWAYS stay in the same split).

Rejection-sampling note: each attempt draws the next full permutation from the
same np.random.default_rng(2026) stream; the first attempt (attempt #5) whose
train+dev splits jointly cover all 23 input digits and all 23 residues is
accepted.  This is fully deterministic and reproducible.

locked_test.jsonl is written once here and sealed with SHA-256 in meta.json.
All downstream scripts in this session MUST NOT read it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

VOCAB_SIZE = 32
SEQ_LEN = 3
EQ_TOKEN = 23
MOD = 23
SEED = 2026

TRAIN_GROUPS = 166
DEV_GROUPS = 55
TEST_GROUPS = 55

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "clock_math"


def all_groups() -> list[tuple[int, int]]:
    return [(a, b) for a in range(MOD) for b in range(a, MOD)]


def group_ordered_problems(group: tuple[int, int]) -> list[tuple[int, int]]:
    a, b = group
    if a == b:
        return [(a, b)]
    return [(a, b), (b, a)]


def _covers_all(pairs: list[tuple[int, int]]) -> tuple[bool, int, int]:
    digits = set()
    residues = set()
    for a, b in pairs:
        digits.add(a)
        digits.add(b)
        residues.add((a + b) % MOD)
    return (len(digits) == MOD and len(residues) == MOD), len(digits), len(residues)


def make_split() -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]], int]:
    groups = all_groups()
    assert len(groups) == 276
    rng = np.random.default_rng(SEED)
    for attempt in range(1, 10001):
        perm = rng.permutation(len(groups))
        shuffled = [groups[int(i)] for i in perm]
        tr = shuffled[:TRAIN_GROUPS]
        dv = shuffled[TRAIN_GROUPS:TRAIN_GROUPS + DEV_GROUPS]
        te = shuffled[TRAIN_GROUPS + DEV_GROUPS:]
        tr_pairs = [p for g in tr for p in group_ordered_problems(g)]
        dv_pairs = [p for g in dv for p in group_ordered_problems(g)]
        tr_ok, _, _ = _covers_all(tr_pairs)
        dv_ok, _, _ = _covers_all(dv_pairs)
        if tr_ok and dv_ok:
            return tr, dv, te, attempt
    raise RuntimeError("failed to find a coverage-satisfying split")


def rows_for_groups(groups: list[tuple[int, int]], split: str) -> list[dict]:
    rows: list[dict] = []
    for g in groups:
        a, b = g
        for x, y in group_ordered_problems(g):
            rows.append(
                {
                    "tokens": [x, y, EQ_TOKEN],
                    "target": (x + y) % MOD,
                    "group": [a, b],
                    "direction": "diag" if a == b else ("ab" if (x, y) == (a, b) else "ba"),
                    "split": split,
                }
            )
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_assertions(tr_groups, dv_groups, te_groups) -> dict:
    sets = {"train": set(tr_groups), "dev": set(dv_groups), "locked_test": set(te_groups)}
    # 1. unordered group intersections = 0
    inter_groups = {
        "train_dev": len(sets["train"] & sets["dev"]),
        "train_test": len(sets["train"] & sets["locked_test"]),
        "dev_test": len(sets["dev"] & sets["locked_test"]),
    }
    # 2. ordered-problem intersections = 0
    ord_sets = {
        name: {p for g in gs for p in group_ordered_problems(g)}
        for name, gs in [("train", tr_groups), ("dev", dv_groups), ("locked_test", te_groups)]
    }
    inter_ord = {
        "train_dev": len(ord_sets["train"] & ord_sets["dev"]),
        "train_test": len(ord_sets["train"] & ord_sets["locked_test"]),
        "dev_test": len(ord_sets["dev"] & ord_sets["locked_test"]),
    }
    # 3. both directions of a non-diagonal group are in the same split
    same_split_violations = 0
    for name in ord_sets:
        for (x, y) in ord_sets[name]:
            if x != y and (y, x) not in ord_sets[name]:
                same_split_violations += 1
    # 4. train & dev cover all 23 input digits and all 23 residues
    cov = {}
    for name, gs in [("train", tr_groups), ("dev", dv_groups), ("locked_test", te_groups)]:
        pairs = [p for g in gs for p in group_ordered_problems(g)]
        ok, nd, nr = _covers_all(pairs)
        cov[name] = {"all_digits": nd, "all_residues": nr, "covers_all": ok}
    # 5. exhaustive partition of all 529 ordered problems
    union_ord = ord_sets["train"] | ord_sets["dev"] | ord_sets["locked_test"]
    total_ordered = len(union_ord)

    assert all(v == 0 for v in inter_groups.values()), inter_groups
    assert all(v == 0 for v in inter_ord.values()), inter_ord
    assert same_split_violations == 0
    assert cov["train"]["covers_all"] and cov["dev"]["covers_all"], cov
    assert total_ordered == MOD * MOD == 529
    assert (len(tr_groups), len(dv_groups), len(te_groups)) == (TRAIN_GROUPS, DEV_GROUPS, TEST_GROUPS)

    return {
        "unordered_group_intersections": inter_groups,
        "ordered_problem_intersections": inter_ord,
        "same_split_violations": same_split_violations,
        "coverage": cov,
        "total_ordered_problems": total_ordered,
        "n_groups": {k: len(v) for k, v in sets.items()},
        "n_ordered": {k: len(v) for k, v in ord_sets.items()},
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tr_groups, dv_groups, te_groups, accepted_attempt = make_split()

    tr_rows = rows_for_groups(tr_groups, "train")
    dv_rows = rows_for_groups(dv_groups, "dev")
    te_rows = rows_for_groups(te_groups, "locked_test")

    write_jsonl(DATA_DIR / "train.jsonl", tr_rows)
    write_jsonl(DATA_DIR / "dev.jsonl", dv_rows)
    write_jsonl(DATA_DIR / "locked_test.jsonl", te_rows)

    audit = run_assertions(tr_groups, dv_groups, te_groups)
    locked_sha = sha256_file(DATA_DIR / "locked_test.jsonl")

    meta = {
        "task": "clock_math_mod23",
        "vocab_size": VOCAB_SIZE,
        "seq_len": SEQ_LEN,
        "eq_token": EQ_TOKEN,
        "mod": MOD,
        "seed": SEED,
        "rng_method": "np.random.default_rng(2026); sequential full permutations; first attempt (index 1-based) whose train+dev jointly cover all 23 digits and all 23 residues accepted",
        "accepted_attempt": accepted_attempt,
        "split_counts_groups": {"train": TRAIN_GROUPS, "dev": DEV_GROUPS, "locked_test": TEST_GROUPS},
        "split_counts_ordered": {
            "train": len(tr_rows),
            "dev": len(dv_rows),
            "locked_test": len(te_rows),
        },
        "metric_conventions": {
            "softmax_vocab": "all 32 vocab entries (no masking)",
            "top1": "argmax over all 32 entries; prediction outside 0..22 counts as wrong",
            "legal_prob": "sum(p[0..22]) recorded separately",
            "accuracy": "group-equal-weight: average both directions per group (diag counted once), then arithmetic mean over groups",
        },
        "locked_test_sha256": locked_sha,
        "sealed": True,
        "audit": audit,
        "files": {
            "train.jsonl": sha256_file(DATA_DIR / "train.jsonl"),
            "dev.jsonl": sha256_file(DATA_DIR / "dev.jsonl"),
        },
    }
    (DATA_DIR / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[data] seed =", SEED, " accepted_attempt =", accepted_attempt)
    print(f"[data] train: {len(tr_groups)} groups / {len(tr_rows)} ordered")
    print(f"[data] dev:   {len(dv_groups)} groups / {len(dv_rows)} ordered")
    print(f"[data] locked_test (SEALED): {len(te_groups)} groups / {len(te_rows)} ordered  sha256={locked_sha}")
    print("[assert] unordered group intersections =", audit["unordered_group_intersections"])
    print("[assert] ordered problem intersections =", audit["ordered_problem_intersections"])
    print("[assert] same-split violations =", audit["same_split_violations"])
    print("[assert] coverage =", audit["coverage"])
    print("[assert] total ordered =", audit["total_ordered_problems"], "== 529 OK")


if __name__ == "__main__":
    main()
