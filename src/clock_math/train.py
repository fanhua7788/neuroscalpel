"""
Specimen II — Clock Math (a + b) mod 23: classic-grokking probe trainer.

* Reuses CausalTransformer from src/model.py unchanged.
* Full-batch training on all ordered train problems (319 for the seed-2026
  split), cross-entropy ONLY on the pos=2 logits (all 32 vocab entries).
* AdamW(lr, betas=(0.9, 0.98), weight_decay), constant LR (classic grokking).
* Saves lightweight snapshots at fixed step nodes; evaluates train/dev only.
* NEVER reads data/clock_math/locked_test.jsonl (sealed until 12/18).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import CausalTransformer, ModelConfig  # noqa: E402

DEFAULT_SNAPSHOT_STEPS = [
    0, 100, 200, 400, 800, 1200, 2000, 3000, 5000, 8000, 12000, 20000, 30000, 40000
]
VOCAB_SIZE = 32
SEQ_LEN = 3
EQ_TOKEN = 23
MOD = 23
PRED_POS = 2


def load_split(path: Path) -> dict:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    tokens = torch.tensor([r["tokens"] for r in rows], dtype=torch.int64)
    targets = torch.tensor([r["target"] for r in rows], dtype=torch.int64)
    groups = [tuple(r["group"]) for r in rows]
    return {"rows": rows, "tokens": tokens, "targets": targets, "groups": groups}


def softmax32(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits.float(), dim=-1)  # all 32 entries, no masking


def compute_metrics(logits_pos2: torch.Tensor, targets: torch.Tensor, groups: list[tuple[int, int]]) -> dict:
    """Accuracy conventions: all-32 softmax/top-1; group-equal-weight accuracy."""
    probs = softmax32(logits_pos2)
    preds = probs.argmax(dim=-1)
    correct = (preds == targets).to(torch.float32)
    legal_prob = probs[:, :MOD].sum(dim=-1)

    group_correct: dict[tuple[int, int], float] = {}
    group_prob: dict[tuple[int, int], float] = {}
    for i, g in enumerate(groups):
        group_correct.setdefault(g, []).append(float(correct[i]))
        group_prob.setdefault(g, []).append(float(legal_prob[i]))

    g_accs = [sum(v) / len(v) for v in group_correct.values()]
    g_probs = [sum(v) / len(v) for v in group_prob.values()]
    acc = float(sum(g_accs) / len(g_accs))
    # Per-direction ordered accuracy for reference
    ordered_acc = float(correct.mean())
    return {
        "group_accuracy": acc,
        "ordered_accuracy": ordered_acc,
        "legal_prob_sum": float(legal_prob.mean()),
        "group_legal_prob_sum": float(sum(g_probs) / len(g_probs)),
        "n_groups": len(g_accs),
        "n_ordered": len(groups),
        "n_correct_ordered": int(correct.sum()),
    }


def group_accuracy_from_tensor(logits_pos2, targets, groups) -> float:
    probs = softmax32(logits_pos2)
    preds = probs.argmax(dim=-1)
    correct = (preds == targets).to(torch.float32)
    gc: dict[tuple[int, int], list[float]] = {}
    for i, g in enumerate(groups):
        gc.setdefault(g, []).append(float(correct[i]))
    return float(sum(sum(v) / len(v) for v in gc.values()) / len(gc))


@torch.no_grad()
def evaluate(model: CausalTransformer, split: dict, loss_fn: torch.nn.Module) -> dict:
    model.eval()
    logits, _, _ = model(split["tokens"])
    pos2 = logits[:, PRED_POS, :]
    loss = loss_fn(pos2, split["targets"]).item()
    m = compute_metrics(pos2, split["targets"], split["groups"])
    m["loss"] = float(loss)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="1L_lr1e-3_wd1.0")
    ap.add_argument("--report-dir", default=str(PROJECT_ROOT / "reports" / "clock_math"))
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.98)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--n-layers", type=int, default=1)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--d-ff", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument(
        "--snapshot-steps",
        default=",".join(str(s) for s in DEFAULT_SNAPSHOT_STEPS),
    )
    args = ap.parse_args()

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else (PROJECT_ROOT / "checkpoints" / "clock_math" / args.run_name)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    snapshot_steps = sorted({int(s) for s in args.snapshot_steps.split(",") if s.strip()})
    if args.steps not in snapshot_steps:
        snapshot_steps = sorted(set(snapshot_steps) | {args.steps})

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

    data_dir = PROJECT_ROOT / "data" / "clock_math"
    train_split = load_split(data_dir / "train.jsonl")
    dev_split = load_split(data_dir / "dev.jsonl")

    cfg = ModelConfig(
        vocab_size=VOCAB_SIZE,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_seq_len=8,
        ln_eps=1e-5,
    )
    model = CausalTransformer(cfg)
    n_params = model.count_params()
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        weight_decay=args.wd,
    )
    loss_fn = torch.nn.CrossEntropyLoss()

    print(
        f"[init] run={args.run_name} params={n_params} n_layers={args.n_layers} "
        f"n_heads={args.n_heads} d_model={args.d_model} d_ff={args.d_ff}"
    )
    print(
        f"[init] train={len(train_split['rows'])} ordered ({len(set(train_split['groups']))} groups), "
        f"dev={len(dev_split['rows'])} ordered ({len(set(dev_split['groups']))} groups)"
    )
    print(f"[init] lr={args.lr} wd={args.wd} betas=({args.beta1},{args.beta2}) steps={args.steps} seed={args.seed}")

    run_meta = {
        "run_name": args.run_name,
        "params": n_params,
        "config": cfg.__dict__,
        "lr": args.lr,
        "wd": args.wd,
        "betas": [args.beta1, args.beta2],
        "steps": args.steps,
        "seed": args.seed,
        "full_batch": True,
        "train_ordered": len(train_split["rows"]),
        "train_groups": len(set(train_split["groups"])),
        "dev_ordered": len(dev_split["rows"]),
        "dev_groups": len(set(dev_split["groups"])),
        "snapshot_steps": snapshot_steps,
        "checkpoint_dir": str(ckpt_dir),
        "locked_test_touched": False,
    }
    (report_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    log_path = report_dir / "train.log"
    log_fh = open(log_path, "w", encoding="utf-8")
    log_fh.write(
        "# step\ttrain_loss\ttrain_group_acc\ttrain_legal_prob\tdev_loss\tdev_group_acc\t"
        "dev_legal_prob\tlr\twall_s\n"
    )

    train_tokens = train_split["tokens"]
    train_targets = train_split["targets"]
    n_train = train_tokens.shape[0]

    def save_snapshot(step: int) -> str:
        path = ckpt_dir / f"step_{step:05d}.pt"
        torch.save(
            {
                "step": step,
                "config": cfg.__dict__,
                "model_state_dict": model.state_dict(),
            },
            path,
        )
        return path.name

    def do_eval_and_log(step: int, train_loss: float, t0: float, lr_now: float) -> tuple[dict, dict]:
        tr_m = evaluate(model, train_split, loss_fn)
        dv_m = evaluate(model, dev_split, loss_fn)
        elapsed = time.perf_counter() - t0
        log_fh.write(
            f"{step}\t{train_loss:.6f}\t{tr_m['group_accuracy']:.6f}\t{tr_m['legal_prob_sum']:.6f}\t"
            f"{dv_m['loss']:.6f}\t{dv_m['group_accuracy']:.6f}\t{dv_m['legal_prob_sum']:.6f}\t"
            f"{lr_now:.6f}\t{elapsed:.2f}\n"
        )
        log_fh.flush()
        return tr_m, dv_m

    t0 = time.perf_counter()
    step = 0
    saved = []
    model.train()

    # Step-0 snapshot + eval (before any optimizer step)
    if 0 in snapshot_steps:
        saved.append(save_snapshot(0))
    tr0, dv0 = do_eval_and_log(0, float("nan"), t0, args.lr)
    print(
        f"step    0  tr_acc {tr0['group_accuracy']:.4f}  dv_acc {dv0['group_accuracy']:.4f}  "
        f"dv_loss {dv0['loss']:.4f}  ({time.perf_counter()-t0:.1f}s)"
    )

    while step < args.steps:
        opt.zero_grad(set_to_none=True)
        logits, _, _ = model(train_tokens)
        logits_pos2 = logits[:, PRED_POS, :]
        loss = loss_fn(logits_pos2, train_targets)
        loss.backward()
        opt.step()
        step += 1

        if step in snapshot_steps:
            saved.append(save_snapshot(step))

        if step % args.eval_every == 0 or step in snapshot_steps or step == args.steps:
            tr_m, dv_m = do_eval_and_log(step, float(loss.item()), t0, args.lr)
            if step % 1000 == 0 or step in snapshot_steps or step == args.steps:
                print(
                    f"step {step:5d}  loss {loss.item():.4f}  tr_acc {tr_m['group_accuracy']:.4f}  "
                    f"dv_acc {dv_m['group_accuracy']:.4f}  dv_loss {dv_m['loss']:.4f}  "
                    f"legal {dv_m['legal_prob_sum']:.4f}  ({time.perf_counter()-t0:.1f}s)"
                )

    log_fh.close()
    model.eval()
    final_tr = evaluate(model, train_split, loss_fn)
    final_dv = evaluate(model, dev_split, loss_fn)
    print(f"[done] {step} steps in {time.perf_counter()-t0:.1f}s  saved={len(saved)} snapshots")
    print(f"[final] train group_acc={final_tr['group_accuracy']:.4f}  dev group_acc={final_dv['group_accuracy']:.4f}")

    (report_dir / "train_final.json").write_text(
        json.dumps(
            {
                "step": step,
                "wall_s": time.perf_counter() - t0,
                "train": final_tr,
                "dev": final_dv,
                "snapshots": sorted(saved),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
