"""
NeuroScalpel Stage 1 — Dual-track controlled synthetic dataset generator.

Track I  Induction  : sequence contains one 5..8 token substring that appears
                      twice (source run at s..s+L-1, copy run at c..c+L-1,
                      separated by a random gap of 1..6 tokens).  The model
                      must use the earlier occurrence to predict the
                      continuation of the later one.
Track II Control     : sequence obeys a fixed local Markov rule
                      token[i+1] = f(token[i]) where f is a single 32-cycle
                      permutation.  Since sequence length <= 32, control
                      sequences contain NO repeated tokens (no-repeat
                      control) and can never be solved by copying; every
                      copied transition in the induction track is forced to
                      disagree with f, so the copy target can never be
                      recovered by the local rule either.

Audit fixes (v3 — data isolation):
  * train.jsonl generation is kept BYTE-IDENTICAL to the version that
    produced checkpoints/model.pt (same seed stream seed+100+i /
    seed+200+i, same shuffle rng).  Do not reorder any RNG call there.
  * dev_ind (200) uses an independent RNG stream from seed + 1_000_000 + i;
    test_ind (500) uses seed + 3_000_000 + i.  The old val.jsonl (seeds
    seed+300+i) collided 100% with train induction rows (seed+100+i for
    i=200..249) — that leak is removed.
  * control_exhaustive_288.jsonl enumerates ALL 32 start tokens × lengths
    24..32 of the known local rule.  It is labelled "known_local_rule_
    exhaustive_control" and is NOT an unseen validation set.
  * pairs_test_j1.jsonl / pairs_test_j2.jsonl / pairs_dev_j2.jsonl corrupt
    ONLY src_b_pos of the chosen j=1 / j=2 induction point.
  * meta.json records the isolation audit:
        - full induction-sequence overlap between train / dev / test = 0
        - prefix-overlap counts up to first pred_pos / all pred_pos
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- #
# Deterministic RNG helpers                                                    #
# --------------------------------------------------------------------------- #
def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def rng_for(seed: int) -> np.random.Generator:
    """Local numpy Generator — avoids global-state bleed across modules."""
    return np.random.default_rng(seed)


# --------------------------------------------------------------------------- #
# Vocabulary & fixed local Markov rule                                         #
# --------------------------------------------------------------------------- #
VOCAB_SIZE = 32
SEQ_MIN = 24
SEQ_MAX = 32
SEED = 1337
GAP_MIN = 1
GAP_MAX = 6

# Independent RNG stream offsets (all far outside train's seed+100..seed+16100)
DEV_SEED_OFFSET = 1_000_000
TEST_SEED_OFFSET = 3_000_000
PAIR_TEST_J1_OFFSET = 5_000_000
PAIR_TEST_J2_OFFSET = 6_000_000
PAIR_DEV_J2_OFFSET = 7_000_000


def _build_markov_rule(seed: int) -> np.ndarray:
    """Fixed local transition rule f : vocab -> vocab for the control track.

    The control track is a *no-repeat* control: any sequence of length <= 32
    must contain no repeated token (otherwise an induction/copy strategy
    could also solve control, contaminating the G1 control criterion).  We
    build a single 32-cycle permutation:
        rule[perm[i]] = perm[(i + 1) % VOCAB_SIZE]
    Any window of length <= 32 along this cycle has distinct tokens.
    """
    rng = rng_for(seed)
    perm = rng.permutation(VOCAB_SIZE).tolist()
    rule = np.zeros(VOCAB_SIZE, dtype=np.int64)
    for i, tok in enumerate(perm):
        rule[tok] = perm[(i + 1) % VOCAB_SIZE]
    return rule


# --------------------------------------------------------------------------- #
# Induction-track generator                                                    #
# --------------------------------------------------------------------------- #
def generate_induction_sequence(
    rng: np.random.Generator,
    rule: np.ndarray,
) -> tuple[list[int], list[dict], dict]:
    """Return (tokens, induction_points, layout).

    layout records src_start / copy_start / run_len / gap for diagnostics.
    """
    length = int(rng.integers(SEQ_MIN, SEQ_MAX + 1))
    run_len = int(rng.integers(5, 9))               # 5..8 inclusive
    gap = int(rng.integers(GAP_MIN, GAP_MAX + 1))   # 1..6 inclusive

    slack = length - 2 * run_len - gap
    assert slack >= 0, (length, run_len, gap)
    s = int(rng.integers(0, slack + 1))             # source run start
    c = s + run_len + gap                           # copy run start

    # Sample the repeated substring WITHOUT replacement → all tokens distinct.
    src_toks = rng.choice(VOCAB_SIZE, size=run_len, replace=False).tolist()
    used = set(src_toks)
    # Every copied transition (src_toks[i-1] -> src_toks[i], i >= 1) must
    # disagree with the control Markov rule.
    for i in range(1, run_len):
        if int(rule[src_toks[i - 1]]) == src_toks[i]:
            forbidden = {src_toks[i], int(rule[src_toks[i - 1]])}
            pool = [t for t in range(VOCAB_SIZE)
                    if t not in used and t not in forbidden]
            new_tok = int(pool[int(rng.integers(0, len(pool)))])
            used.discard(src_toks[i])
            used.add(new_tok)
            src_toks[i] = new_tok

    tokens = rng.integers(0, VOCAB_SIZE, size=length).tolist()
    tokens[s:s + run_len] = src_toks
    tokens[c:c + run_len] = src_toks

    induction_points: list[dict] = []
    for j in range(1, run_len):                     # j >= 1 only
        induction_points.append({
            "pred_pos": c + j - 1,
            "target_pos": c + j,
            "target_tok": int(src_toks[j]),
            "src_a_pos": s + j - 1,
            "src_b_pos": s + j,
        })

    layout = {"src_start": s, "copy_start": c, "run_len": run_len, "gap": gap}
    return tokens, induction_points, layout


# --------------------------------------------------------------------------- #
# Control-track generator                                                      #
# --------------------------------------------------------------------------- #
def generate_control_sequence(rng: np.random.Generator, rule: np.ndarray) -> list[int]:
    """A pure deterministic Markov sequence: token[i+1] = rule[token[i]]."""
    length = int(rng.integers(SEQ_MIN, SEQ_MAX + 1))
    tokens = [int(rng.integers(0, VOCAB_SIZE))]
    for _ in range(length - 1):
        tokens.append(int(rule[tokens[-1]]))
    return tokens


# --------------------------------------------------------------------------- #
# Pair builder (clean / corrupted differ ONLY at src_b_pos)                    #
# --------------------------------------------------------------------------- #
def build_pairs_for_point(
    rows: list[dict],
    j_index: int,            # 0 -> j=1 point, 1 -> j=2 point
    seed_base: int,
    split: str,
    j_label: int,
    rule: np.ndarray,
) -> list[dict]:
    pairs: list[dict] = []
    for i, row in enumerate(rows):
        toks = row["tokens"]
        pts = row["induction_points"]
        assert len(pts) > j_index, (i, len(pts), j_index)
        pt = pts[j_index]
        pred_pos = int(pt["pred_pos"])
        target_pos = int(pt["target_pos"])
        target_tok = int(pt["target_tok"])
        src_a_pos = int(pt["src_a_pos"])
        src_b_pos = int(pt["src_b_pos"])
        src_a_tok = int(toks[src_a_pos])
        src_b_tok = int(toks[src_b_pos])
        assert target_tok == src_b_tok

        forbidden = {target_tok, int(rule[src_a_tok])}
        candidates = [t for t in range(VOCAB_SIZE) if t not in forbidden]
        prng = np.random.default_rng(seed_base + i)
        corrupted_tok = int(candidates[int(prng.integers(0, len(candidates)))])

        corrupted = list(toks)
        corrupted[src_b_pos] = corrupted_tok
        pre_diffs = [j for j in range(pred_pos) if toks[j] != corrupted[j]]
        assert pre_diffs == [src_b_pos], (i, pre_diffs, src_b_pos)
        assert src_b_pos < pred_pos

        pairs.append({
            "pair_idx": i,
            "split": split,
            "j": j_label,
            "track": "induction",
            "tokens_clean": toks,
            "tokens_corrupted": corrupted,
            "pred_pos": pred_pos,
            "target_pos": target_pos,
            "target_tok": target_tok,
            "src_a_pos": src_a_pos,
            "src_b_pos": src_b_pos,
            "src_a_tok": src_a_tok,
            "src_b_tok": src_b_tok,
            "corrupted_tok": corrupted_tok,
        })
    return pairs


# --------------------------------------------------------------------------- #
# Isolation audit helpers                                                       #
# --------------------------------------------------------------------------- #
def _full_key(row: dict) -> tuple[int, ...]:
    return tuple(int(t) for t in row["tokens"])


def _prefix_at_first_pred(row: dict) -> tuple[int, ...]:
    toks = row["tokens"]
    first_pt = row["induction_points"][0]
    return tuple(int(t) for t in toks[: int(first_pt["pred_pos"]) + 1])


def _all_point_prefixes(row: dict) -> set[tuple[int, ...]]:
    toks = row["tokens"]
    out = set()
    for pt in row["induction_points"]:
        out.add(tuple(int(t) for t in toks[: int(pt["pred_pos"]) + 1]))
    return out


def compute_isolation_audit(
    train_rows: list[dict],
    dev_rows: list[dict],
    test_rows: list[dict],
) -> dict:
    train_ind = [r for r in train_rows if r["track"] == "induction"]

    def full_overlap(a: list[dict], b: list[dict]) -> int:
        return len({_full_key(r) for r in a} & {_full_key(r) for r in b})

    def prefix_overlap_first_pred(a: list[dict], b: list[dict]) -> int:
        sa = {_prefix_at_first_pred(r) for r in a}
        sb = {_prefix_at_first_pred(r) for r in b}
        return sum(1 for r in b if _prefix_at_first_pred(r) in sa)

    def prefix_overlap_all_points(a: list[dict], b: list[dict]) -> int:
        sa: set[tuple[int, ...]] = set()
        for r in a:
            sa |= _all_point_prefixes(r)
        cnt = 0
        for r in b:
            if _all_point_prefixes(r) & sa:
                cnt += 1
        return cnt

    audit = {
        "n_train_ind": len(train_ind),
        "n_train_ctrl": sum(1 for r in train_rows if r["track"] == "control"),
        "n_dev_ind": len(dev_rows),
        "n_test_ind": len(test_rows),
        "full_sequence_overlap": {
            "train_dev": full_overlap(train_ind, dev_rows),
            "train_test": full_overlap(train_ind, test_rows),
            "dev_test": full_overlap(dev_rows, test_rows),
        },
        "prefix_overlap_at_first_pred_pos": {
            "dev_vs_train": prefix_overlap_first_pred(train_ind, dev_rows),
            "test_vs_train": prefix_overlap_first_pred(train_ind, test_rows),
            "dev_vs_test": prefix_overlap_first_pred(dev_rows, test_rows),
        },
        "prefix_overlap_all_induction_points": {
            "dev_vs_train": prefix_overlap_all_points(train_ind, dev_rows),
            "test_vs_train": prefix_overlap_all_points(train_ind, test_rows),
            "dev_vs_test": prefix_overlap_all_points(dev_rows, test_rows),
        },
        "prefix_definition": (
            "prefix up to a pred_pos = tokens[:pred_pos + 1], inclusive of "
            "the prediction row token; first_pred_pos = induction_points[0]["
            "'pred_pos'] (j = 1).  Full sequence overlap compares complete "
            "token tuples.  Prefix counts are numbers of dev/test sequences "
            "whose prefix matches any sequence prefix of the other split."
        ),
    }
    return audit


# --------------------------------------------------------------------------- #
# Dataset builder                                                              #
# --------------------------------------------------------------------------- #
def build_dataset(
    out_dir: str | os.PathLike[str] = "data",
    seed: int = SEED,
    n_train: int = 20000,
    induction_ratio: float = 0.8,
    n_dev_ind: int = 200,
    n_test_ind: int = 500,
) -> None:
    set_global_seed(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rule = _build_markov_rule(seed + 1)
    rng = rng_for(seed + 2)

    n_train_ind = int(n_train * induction_ratio)
    n_train_ctrl = n_train - n_train_ind

    def write_jsonl(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ---- Train (MUST remain byte-identical to the 60k-checkpoint dataset) ----
    train_rows: list[dict] = []
    for i in range(n_train_ind):
        rng_i = np.random.default_rng(seed + 100 + i)
        toks, pts, _layout = generate_induction_sequence(rng_i, rule)
        train_rows.append({
            "track": "induction",
            "tokens": toks,
            "induction_points": pts,
        })
    for i in range(n_train_ctrl):
        rng_i = np.random.default_rng(seed + 200 + i)
        toks = generate_control_sequence(rng_i, rule)
        train_rows.append({"track": "control", "tokens": toks})
    rng.shuffle(train_rows)
    write_jsonl(out / "train.jsonl", train_rows)

    # ---- Dev induction: independent stream seed + 1_000_000 + i ----
    dev_rows: list[dict] = []
    for i in range(n_dev_ind):
        rng_i = np.random.default_rng(seed + DEV_SEED_OFFSET + i)
        toks, pts, _layout = generate_induction_sequence(rng_i, rule)
        dev_rows.append({
            "track": "induction",
            "tokens": toks,
            "induction_points": pts,
        })
    write_jsonl(out / "dev_ind.jsonl", dev_rows)

    # ---- Test induction: independent stream seed + 3_000_000 + i ----
    test_rows: list[dict] = []
    for i in range(n_test_ind):
        rng_i = np.random.default_rng(seed + TEST_SEED_OFFSET + i)
        toks, pts, _layout = generate_induction_sequence(rng_i, rule)
        test_rows.append({
            "track": "induction",
            "tokens": toks,
            "induction_points": pts,
        })
    write_jsonl(out / "test_ind.jsonl", test_rows)

    # ---- Exhaustive control: all 32 starts × lengths 24..32 = 288 ----
    control_rows: list[dict] = []
    for start in range(VOCAB_SIZE):
        for length in range(SEQ_MIN, SEQ_MAX + 1):
            tokens = [start]
            while len(tokens) < length:
                tokens.append(int(rule[tokens[-1]]))
            assert len(set(tokens)) == length, "control sequence must have no repeats"
            control_rows.append({
                "track": "control",
                "control_id": f"start{start:02d}_len{length}",
                "start": start,
                "length": length,
                "tokens": tokens,
                "eval_role": "known_local_rule_exhaustive_control",
            })
    assert len(control_rows) == VOCAB_SIZE * (SEQ_MAX - SEQ_MIN + 1) == 288
    write_jsonl(out / "control_exhaustive_288.jsonl", control_rows)

    # ---- Activation patching pair sets (only src_b_pos corrupted) ----
    pairs_test_j1 = build_pairs_for_point(
        test_rows, j_index=0, seed_base=seed + PAIR_TEST_J1_OFFSET,
        split="test_j1", j_label=1, rule=rule,
    )
    pairs_test_j2 = build_pairs_for_point(
        test_rows, j_index=1, seed_base=seed + PAIR_TEST_J2_OFFSET,
        split="test_j2", j_label=2, rule=rule,
    )
    pairs_dev_j2 = build_pairs_for_point(
        dev_rows, j_index=1, seed_base=seed + PAIR_DEV_J2_OFFSET,
        split="dev_j2", j_label=2, rule=rule,
    )
    write_jsonl(out / "pairs_test_j1.jsonl", pairs_test_j1)
    write_jsonl(out / "pairs_test_j2.jsonl", pairs_test_j2)
    write_jsonl(out / "pairs_dev_j2.jsonl", pairs_dev_j2)

    # ---- Isolation audit ----
    isolation = compute_isolation_audit(train_rows, dev_rows, test_rows)
    assert isolation["full_sequence_overlap"]["train_dev"] == 0
    assert isolation["full_sequence_overlap"]["train_test"] == 0
    assert isolation["full_sequence_overlap"]["dev_test"] == 0

    # ---- meta.json ----
    meta = {
        "seed": seed,
        "vocab_size": VOCAB_SIZE,
        "seq_min": SEQ_MIN,
        "seq_max": SEQ_MAX,
        "gap_min": GAP_MIN,
        "gap_max": GAP_MAX,
        "markov_rule": rule.tolist(),
        "markov_rule_cycle": {"type": "single_32_cycle", "length": VOCAB_SIZE},
        "n_train": n_train,
        "induction_ratio": induction_ratio,
        "n_train_ind": n_train_ind,
        "n_train_ctrl": n_train_ctrl,
        "n_dev_ind": n_dev_ind,
        "n_test_ind": n_test_ind,
        "n_control_exhaustive": len(control_rows),
        "control_exhaustive_role": (
            "known_local_rule_exhaustive_control (已知局部规则穷举对照; "
            "NOT an unseen validation set)"
        ),
        "rng_seed_streams": {
            "train_induction": "seed + 100 + i, i=0..15999",
            "train_control": "seed + 200 + i, i=0..3999",
            "dev_ind": "seed + 1000000 + i, i=0..199",
            "test_ind": "seed + 3000000 + i, i=0..499",
            "pairs_test_j1": "corruption rng seed + 5000000 + i",
            "pairs_test_j2": "corruption rng seed + 6000000 + i",
            "pairs_dev_j2": "corruption rng seed + 7000000 + i",
        },
        "isolation": isolation,
    }
    (out / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[data] wrote {out} : train={len(train_rows)}  dev_ind={len(dev_rows)}  "
        f"test_ind={len(test_rows)}  control_exhaustive={len(control_rows)}  "
        f"pairs(test_j1/test_j2/dev_j2)={len(pairs_test_j1)}/{len(pairs_test_j2)}/{len(pairs_dev_j2)}"
    )
    print(
        "[data] isolation : full_overlap="
        f"{isolation['full_sequence_overlap']}  prefix_overlap(first pred_pos)="
        f"{isolation['prefix_overlap_at_first_pred_pos']}"
    )


def load_jsonl(path: str | os.PathLike[str]) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--induction-ratio", type=float, default=0.8)
    ap.add_argument("--n-dev-ind", type=int, default=200)
    ap.add_argument("--n-test-ind", type=int, default=500)
    args = ap.parse_args()
    build_dataset(
        out_dir=args.out_dir,
        seed=args.seed,
        n_train=args.n_train,
        induction_ratio=args.induction_ratio,
        n_dev_ind=args.n_dev_ind,
        n_test_ind=args.n_test_ind,
    )
