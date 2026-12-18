"""
NeuroScalpel Stage 1 — trainer for the tiny Decoder-only Transformer.

Reads train.jsonl produced by data.py, trains on CPU with a fully fixed seed,
writes checkpoints/model.pt plus its SHA-256, and logs every step to
reports/train.log.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Allow running either as `python -m src.train` or from the repo root.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import VOCAB_SIZE, SEQ_MAX, load_jsonl, set_global_seed     # noqa: E402
from src.model import CausalTransformer, ModelConfig                      # noqa: E402


# --------------------------------------------------------------------------- #
# Seed rig                                                                    #
# --------------------------------------------------------------------------- #
def set_global_seed_all(seed: int) -> None:
    """Sets every RNG backend we touch.  Copied from torch 2.x best-practice."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    # CPU-only run; cudnn flags are effectively no-ops on CPU but set them
    # anyway so we never forget on a future CUDA port.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- #
# Data                                                                        #
# --------------------------------------------------------------------------- #
class SeqDataset(Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> list[int]:
        return self.rows[idx]["tokens"]


def collate_varlen(batch: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad to the longest sequence in the batch and return true lengths.

    Padding uses token id 0, which is ALSO a legitimate vocabulary token — so
    the loss MUST receive the true lengths and mask padded targets with
    ignore_index=-100 (see next_token_loss).  Never rely on token id alone to
    detect padding.
    """
    maxlen = max(len(b) for b in batch)
    tokens = torch.zeros(len(batch), maxlen, dtype=torch.int64)
    lengths = torch.tensor([len(b) for b in batch], dtype=torch.int64)
    for i, b in enumerate(batch):
        tokens[i, :len(b)] = torch.tensor(b, dtype=torch.int64)
    return tokens, lengths


# --------------------------------------------------------------------------- #
# Opt / LR schedule                                                           #
# --------------------------------------------------------------------------- #
def build_optimizer(model: torch.nn.Module, lr: float, wd: float):
    # weight decay only on non-bias, non-LN params — standard GPT recipe.
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": wd},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )


def cosine_lr(step: int, warmup: int, steps: int, lr_max: float, lr_min: float) -> float:
    if step < warmup:
        return lr_max * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + np.cos(np.pi * progress))


# --------------------------------------------------------------------------- #
# Loss                                                                        #
# --------------------------------------------------------------------------- #
def next_token_loss(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """Teacher-forcing CE with explicit ignore_index mask for padded positions.

    logits[i] predicts tokens[i+1].  A target at sequence position p is valid
    iff 1 <= p < lengths[b]; padded targets (p >= lengths[b]) are replaced by
    -100 so that pad token id 0 never contaminates the loss.
    """
    logits_s = logits[:, :-1, :].contiguous()                 # [B, T-1, V]
    tgt = tokens[:, 1:].contiguous().clone()                  # [B, T-1]
    pos = torch.arange(1, tokens.size(1), device=tokens.device).unsqueeze(0)  # [1, T-1]
    valid = pos < lengths.unsqueeze(1)                        # [B, T-1]
    tgt = tgt.masked_fill(~valid, -100)
    loss = F.cross_entropy(
        logits_s.reshape(-1, logits_s.size(-1)),
        tgt.reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )
    return loss


# --------------------------------------------------------------------------- #
# Train                                                                       #
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--report-dir", default="reports")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr-min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--d-ff", type=int, default=128)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--n-layers", type=int, default=2)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)
    report_dir = Path(args.report_dir); report_dir.mkdir(parents=True, exist_ok=True)

    set_global_seed_all(args.seed)
    # Also set legacy global seed for the data loader's internal shuffle.
    set_global_seed(args.seed)

    train_rows = load_jsonl(data_dir / "train.jsonl")
    # v3 isolated data no longer generates the leaked val.jsonl; use the
    # isolated dev set (dev_ind.jsonl) for logging-only validation instead.
    dev_path = data_dir / "dev_ind.jsonl"
    val_path = data_dir / "val.jsonl"
    val_rows = load_jsonl(dev_path) if dev_path.exists() else load_jsonl(val_path)
    val_ind = [r for r in val_rows if r["track"] == "induction"]
    val_ctrl = [r for r in val_rows if r["track"] == "control"]
    val_sets = [("val_ind", val_ind)] + ([("val_ctrl", val_ctrl)] if val_ctrl else [])

    train_dl = DataLoader(
        SeqDataset(train_rows),
        batch_size=args.batch,
        shuffle=True,
        collate_fn=collate_varlen,
        drop_last=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    cfg = ModelConfig(
        vocab_size=VOCAB_SIZE,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_seq_len=SEQ_MAX + 4,  # safety margin
    )
    model = CausalTransformer(cfg)
    print(f"[init] params = {model.count_params()}")

    opt = build_optimizer(model, lr=args.lr, wd=args.wd)

    # ---- Pre-run: sanity-check loss on a single batch ----
    model.train()
    it = iter(train_dl)
    sample_batch, sample_lengths = next(it)
    with torch.no_grad():
        logits0, _, _ = model(sample_batch)
        loss0 = next_token_loss(logits0, sample_batch, sample_lengths).item()
    print(f"[sanity] initial loss = {loss0:.4f}  (vocab={VOCAB_SIZE} → random ~{np.log(VOCAB_SIZE):.3f})")

    # ---- Train loop ----
    log_path = report_dir / "train.log"
    with open(log_path, "w", encoding="utf-8") as log_fh:
        log_fh.write(
            "# step\ttrain_loss\tval_ind_loss\tval_ctrl_loss\tlr\twall_s\n"
        )

        model.train()
        t0 = time.perf_counter()
        step = 0
        epoch = 0

        while step < args.steps:
            epoch += 1
            for batch, lengths in train_dl:
                lr_now = cosine_lr(step, args.warmup, args.steps, args.lr, args.lr_min)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now

                opt.zero_grad(set_to_none=True)
                logits, _, _ = model(batch)
                loss = next_token_loss(logits, batch, lengths)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                step += 1

                if step % 20 == 0 or step == args.steps:
                    # Val losses, with eval-flag + no_grad.
                    model.eval()
                    with torch.no_grad():
                        val_losses = {}
                        for name, rows in val_sets:
                            vbatch, vlengths = collate_varlen([r["tokens"] for r in rows])
                            vlogits, _, _ = model(vbatch)
                            val_losses[name] = next_token_loss(vlogits, vbatch, vlengths).item()
                    model.train()

                    elapsed = time.perf_counter() - t0
                    ctrl_loss = val_losses.get("val_ctrl", float("nan"))
                    line = (
                        f"{step}\t{loss.item():.4f}\t{val_losses['val_ind']:.4f}\t"
                        f"{ctrl_loss:.4f}\t{lr_now:.6f}\t{elapsed:.1f}\n"
                    )
                    log_fh.write(line)
                    log_fh.flush()

                    if step % 200 == 0 or step == args.steps:
                        print(
                            f"step {step:4d}  loss {loss.item():.4f}  "
                            f"ind {val_losses['val_ind']:.4f}  "
                            f"ctrl {ctrl_loss:.4f}  "
                            f"lr {lr_now:.6f}  ({elapsed:.0f}s)"
                        )

                if step >= args.steps:
                    break

        print(f"[done] {step} steps in {time.perf_counter() - t0:.1f}s")

    # ---- Save checkpoint ----
    ckpt = {
        "config": cfg.__dict__,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "step": step,
        "seed": args.seed,
        "rng_states": {
            "torch": torch.random.get_rng_state(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }
    ckpt_path = ckpt_dir / "model.pt"
    torch.save(ckpt, ckpt_path)

    # ---- SHA-256 over the raw checkpoint bytes ----
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    (ckpt_dir / "sha256.txt").write_text(sha, encoding="utf-8")
    print(f"[ckpt] saved {ckpt_path}  sha256={sha}")

    # ---- Final val ----
    model.eval()
    with torch.no_grad():
        for name, rows in val_sets:
            vbatch, vlengths = collate_varlen([r["tokens"] for r in rows])
            vlogits, _, _ = model(vbatch)
            vl = next_token_loss(vlogits, vbatch, vlengths).item()
            print(f"[final] {name} val_loss = {vl:.4f}")


if __name__ == "__main__":
    main()
