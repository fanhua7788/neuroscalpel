"""
Export cross-runtime reference fixtures for the dual-specimen parity suite.

Outputs (NOT under web/public/assets/):
  web/tests/fixtures/clock_math_parity.json
      * step 5000 baseline on all 529 ordered clock problems
      * step 30000 baseline on all 529 ordered problems
      * step 30000 single-head zero ablation L0H0..L0H3 on all 529 problems
  web/tests/fixtures/memory_brain_ext_parity.json
      * 8 single-head zero ablations (L0H0..L1H3)
      * cross-layer zero ablation L0H0+L1H3
      * headScales reference: identity 1.0, 0.0, -1.0, 0.5, 2.0
      * H0/H3 single + dual activation patching at pred_pos
      * Layer-0 source-position patching at src_b_pos
      * short prefix T=11 and boundary lengths T=24 / T=32

Reference is PyTorch CPU FP32 with torch.set_num_threads(1), explicit matmul.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clock_math.probe_eval import load_model  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
CLOCK_DATA_DIR = DATA_DIR / "clock_math"
CLOCK_ASSET_DIR = PROJECT_ROOT / "web" / "public" / "assets" / "clock_math"
FIXTURE_DIR = PROJECT_ROOT / "web" / "tests" / "fixtures"
REPORT_DIR = PROJECT_ROOT / "reports" / "clock_math"
CLOCK_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "clock_math" / "1L_lr2e-3_wd1.0"
MEMORY_CKPT = PROJECT_ROOT / "checkpoints" / "model.pt"

MOD = 23
EQ = 23
PRED_POS = 2
ROUND_DECIMALS = 7


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, "r", encoding="utf-8") if line.strip()]


def round_nested(t: torch.Tensor, nd: int = ROUND_DECIMALS) -> list:
    arr = t.detach().cpu().float().numpy().astype("float64")
    return [[round(float(v), nd) for v in row] for row in arr.tolist()]


def flat_round(t: torch.Tensor, nd: int = ROUND_DECIMALS) -> list[float]:
    arr = t.detach().cpu().float().numpy().astype("float64").reshape(-1).tolist()
    return [round(float(v), nd) for v in arr]


# --------------------------------------------------------------------------- #
# PyTorch reference forward supporting zero_heads / patch_list / head_scales  #
# --------------------------------------------------------------------------- #
def reference_forward(
    model,
    tokens: list[int],
    zero_heads: set[tuple[int, int]] | None = None,
    patch_list: list[dict] | None = None,
    head_scales: dict[tuple[int, int], float] | None = None,
    return_head_attn: bool = True,
):
    cfg = model.cfg
    idx = torch.tensor([tokens], dtype=torch.int64)
    B, T = idx.shape
    pos = torch.arange(T).unsqueeze(0)
    x = model.token_embed(idx) + model.pos_embed(pos)
    x = x.float()

    zero_heads = zero_heads or set()
    patch_list = patch_list or []
    head_scales = head_scales or {}

    heads_all: list[list[torch.Tensor]] = []
    attn_all: list[list[torch.Tensor]] = [] if return_head_attn else None

    for L in range(cfg.n_layers):
        residual = x
        x_n = model.lns_attn[L](x)
        attn = model.attns[L]
        q = attn.W_Q(x_n).reshape(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
        k = attn.W_K(x_n).reshape(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
        v = attn.W_V(x_n).reshape(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)).float() * attn.scale
        scores = scores.masked_fill(attn.causal_mask[:T, :T], float("-inf"))
        attn_w = F.softmax(scores, dim=-1)
        h_out = torch.matmul(attn_w, v)

        per_head: list[torch.Tensor] = []
        for h in range(attn.n_heads):
            z_h = h_out[:, h].contiguous()
            if (L, h) in zero_heads:
                z_h = torch.zeros_like(z_h)
            for p in patch_list:
                if p["layer"] == L and p["head"] == h:
                    ppos = p["pos"]
                    z_h[:, ppos, :] = p["z_src"].to(z_h.device, z_h.dtype)
            if (L, h) in head_scales:
                scale_t = torch.tensor(float(head_scales[(L, h)]), dtype=torch.float32)
                z_h = z_h * scale_t
            per_head.append(z_h)

        heads_all.append(per_head)
        z_concat = torch.cat(per_head, dim=-1)
        attn_out = attn.W_O(z_concat)
        if attn_all is not None:
            attn_all.append([attn_w[:, h].contiguous() for h in range(attn.n_heads)])
        x = residual + attn_out
        residual = x
        x = model.lns_ff[L](x)
        x = model.ff[L](x)
        x = residual + x

    x = model.ln_final(x)
    logits = model.lm_head(x)
    return logits.float(), heads_all, attn_all


def output_record(model, tokens, zero_heads=None, patch_list=None, head_scales=None, pred_pos=None) -> dict:
    logits, _heads, attn = reference_forward(
        model, tokens, zero_heads=zero_heads, patch_list=patch_list,
        head_scales=head_scales, return_head_attn=True,
    )
    logits = logits[0].float()
    probs = F.softmax(logits, dim=-1)
    n_layers = int(model.cfg.n_layers)
    n_heads = int(model.cfg.n_heads)
    top1_all = [int(x) for x in logits.argmax(dim=-1).tolist()]
    if pred_pos is None:
        pred_pos = logits.shape[0] - 1
    return {
        "logits": round_nested(logits),
        "probs": round_nested(probs),
        "attention": [
            [round_nested(attn[L][h][0]) for h in range(n_heads)]
            for L in range(n_layers)
        ],
        "top1": int(top1_all[pred_pos]),
        "top1_all": top1_all,
    }


# --------------------------------------------------------------------------- #
# Clock math fixture                                                          #
# --------------------------------------------------------------------------- #
def build_clock_fixture() -> dict:
    manifest = json.loads((REPORT_DIR / "freeze_manifest.json").read_text(encoding="utf-8"))
    early_path = PROJECT_ROOT / manifest["locked_checkpoints"]["early"]["path"]
    late_path = PROJECT_ROOT / manifest["locked_checkpoints"]["late"]["path"]
    assert sha256_file(early_path) == manifest["locked_checkpoints"]["early"]["sha256"]
    assert sha256_file(late_path) == manifest["locked_checkpoints"]["late"]["sha256"]

    early_model, early_step, _ = load_model(early_path)
    late_model, late_step, _ = load_model(late_path)
    assert early_step == 5000 and late_step == 30000

    problems = []
    seqs = []
    for a in range(MOD):
        for b in range(MOD):
            problems.append(
                {
                    "idx": len(problems),
                    "a": a,
                    "b": b,
                    "tokens": [a, b, EQ],
                    "target": (a + b) % MOD,
                    "group": [min(a, b), max(a, b)],
                }
            )
            seqs.append([a, b, EQ])
    assert len(problems) == 529
    x = torch.tensor(seqs, dtype=torch.int64)  # [529, 3]

    def eval_batch(model, zero_heads=None) -> dict:
        model.eval()
        with torch.no_grad():
            logits, _, _ = model(x, zero_heads=zero_heads or None)
        logits = logits.float()  # [529, 3, 32]
        pos2 = logits[:, PRED_POS, :]
        top1 = [int(v) for v in pos2.argmax(dim=-1).tolist()]
        flat = logits.reshape(-1, PRED_POS + 1, 32)  # ensure shape check only
        out_logits = []
        for i in range(len(problems)):
            out_logits.append(flat_round(logits[i]))  # 96 floats per problem [T,32]
        n_correct = sum(1 for i, p in enumerate(problems) if top1[i] == p["target"])
        return {"logits": out_logits, "top1": top1, "top1_correct": n_correct, "n_problems": len(problems)}

    early_baseline = eval_batch(early_model)
    late_baseline = eval_batch(late_model)
    late_zero = {}
    for h in range(4):
        name = f"L0H{h}"
        late_zero[name] = eval_batch(late_model, zero_heads={(0, h)})

    export_early = json.loads((CLOCK_ASSET_DIR / "early_manifest.json").read_text(encoding="utf-8"))
    export_late = json.loads((CLOCK_ASSET_DIR / "late_manifest.json").read_text(encoding="utf-8"))
    assert export_early["source_checkpoint_sha256"] == manifest["locked_checkpoints"]["early"]["sha256"]
    assert export_late["source_checkpoint_sha256"] == manifest["locked_checkpoints"]["late"]["sha256"]
    assert sha256_file(CLOCK_ASSET_DIR / "early_step5000.bin") == export_early["weights_sha256"]
    assert sha256_file(CLOCK_ASSET_DIR / "late_step30000.bin") == export_late["weights_sha256"]

    return {
        "schema_version": 1,
        "description": (
            "PyTorch CPU FP32 reference for Specimen II Clock Math: full logits [T=3, 32] "
            "flattened to 96 floats per ordered problem for all 529 problems, for early "
            "step5000 baseline, late step30000 baseline, and late step30000 L0H0..L0H3 "
            "single-head zero ablations."
        ),
        "reference": {
            "runtime": "PyTorch CPU FP32",
            "torch_version": torch.__version__,
            "torch_num_threads": int(torch.get_num_threads()),
            "dtype": "float32",
            "explicit_matmul": True,
            "fused_attention": False,
            "float_rounding_decimals": ROUND_DECIMALS,
        },
        "tolerance": {
            "hard_max_abs_logit": 1e-4,
            "target_stretch_max_abs_logit": 1e-5,
            "top1_exact": True,
        },
        "task": {"seq_len": 3, "pred_pos": 2, "mod": 23, "eq_token": 23, "vocab_size": 32},
        "problems": problems,
        "models": {
            "early_step5000": {
                "weights_file": "web/public/assets/clock_math/early_step5000.bin",
                "manifest_file": "web/public/assets/clock_math/early_manifest.json",
                "checkpoint_sha256": manifest["locked_checkpoints"]["early"]["sha256"],
                "weights_sha256": export_early["weights_sha256"],
                "baseline": early_baseline,
            },
            "late_step30000": {
                "weights_file": "web/public/assets/clock_math/late_step30000.bin",
                "manifest_file": "web/public/assets/clock_math/late_manifest.json",
                "checkpoint_sha256": manifest["locked_checkpoints"]["late"]["sha256"],
                "weights_sha256": export_late["weights_sha256"],
                "baseline": late_baseline,
                "zero_ablation": late_zero,
            },
        },
    }


# --------------------------------------------------------------------------- #
# Memory brain extension fixture                                              #
# --------------------------------------------------------------------------- #
def make_run(
    model,
    run_id: str,
    state: str,
    input_kind: str,
    tokens: list[int],
    pred_pos: int,
    *,
    zero_heads: set[tuple[int, int]] | None = None,
    patch_list: list[dict] | None = None,
    head_scales: dict[tuple[int, int], float] | None = None,
    zero_labels: list[str] | None = None,
    patch_heads: list[str] | None = None,
    patch_pos: int | None = None,
    patch_site: str | None = None,
    head_scales_labels: dict[str, float] | None = None,
) -> dict:
    rec = output_record(
        model, tokens, zero_heads=zero_heads, patch_list=patch_list,
        head_scales=head_scales, pred_pos=pred_pos,
    )
    run = {
        "run_id": run_id,
        "state": state,
        "input": input_kind,
        "zero_heads": zero_labels or [],
        "patch_heads": patch_heads or [],
        "patch_pos": patch_pos,
        "head_scales": head_scales_labels or {},
        "logits": rec["logits"],
        "probs": rec["probs"],
        "attention": rec["attention"],
        "top1": rec["top1"],
        "top1_all": rec["top1_all"],
    }
    if patch_site is not None:
        run["patch_site"] = patch_site
    return run


def build_memory_ext_fixture() -> dict:
    torch.set_num_threads(1)
    model, step, _cfg_dict = load_model(MEMORY_CKPT)
    assert step == 60000
    assert model.cfg.n_layers == 2 and model.cfg.n_heads == 4

    pairs_dev = load_jsonl(DATA_DIR / "pairs_dev_j2.jsonl")
    pairs_test_j1 = load_jsonl(DATA_DIR / "pairs_test_j1.jsonl")
    controls = load_jsonl(DATA_DIR / "control_exhaustive_288.jsonl")
    data_meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))
    rule = [int(v) for v in data_meta["markov_rule"]]

    p86 = pairs_dev[86]
    t0 = pairs_test_j1[0]

    def baseline_heads(tokens: list[int]):
        x = torch.tensor([tokens], dtype=torch.int64)
        with torch.no_grad():
            logits, heads, _ = model(x)
        # guard: reference_forward must match model.forward logits bit-exact
        ref_logits, _, _ = reference_forward(model, tokens)
        assert torch.equal(logits.float(), ref_logits), "reference_forward baseline mismatch"
        return heads

    heads_clean_86 = baseline_heads(list(p86["tokens_clean"]))
    heads_clean_t0 = baseline_heads(list(t0["tokens_clean"]))

    def patch_spec(heads_clean, layer: int, head: int, pos: int) -> dict:
        return {
            "layer": layer,
            "head": head,
            "pos": pos,
            "z_src": heads_clean[layer][head][0, pos, :].detach().clone(),
        }

    fixtures: list[dict] = []

    # ---- Fixture A: dev086 j=2 (T=32) with full intervention matrix ----
    tokens_86 = list(p86["tokens_clean"])
    corr_86 = list(p86["tokens_corrupted"])
    pred_86 = int(p86["pred_pos"])
    src_b_86 = int(p86["src_b_pos"])
    runs_86 = [
        make_run(model, "baseline_clean", "baseline", "clean", tokens_86, pred_86),
    ]
    # 8 single-head zero ablations + cross-layer L0H0+L1H3
    for L in range(2):
        for H in range(4):
            lbl = f"L{L}H{H}"
            runs_86.append(
                make_run(
                    model, f"zero_{lbl}", "zero_ablation", "clean", tokens_86, pred_86,
                    zero_heads={(L, H)}, zero_labels=[lbl],
                )
            )
    runs_86.append(
        make_run(
            model, "zero_L0H0_L1H3", "zero_ablation", "clean", tokens_86, pred_86,
            zero_heads={(0, 0), (1, 3)}, zero_labels=["L0H0", "L1H3"],
        )
    )
    # corrupted forward
    runs_86.append(make_run(model, "corrupted", "corrupted", "corrupted", corr_86, pred_86))
    # H0/H3 single + dual activation patching at pred_pos
    for run_id, labels, refs in [
        ("patch_pred_H0", ["L1H0"], [(1, 0)]),
        ("patch_pred_H3", ["L1H3"], [(1, 3)]),
        ("patch_pred_H0_H3", ["L1H0", "L1H3"], [(1, 0), (1, 3)]),
    ]:
        plist = [patch_spec(heads_clean_86, L, H, pred_86) for L, H in refs]
        runs_86.append(
            make_run(
                model, run_id, "activation_patching", "corrupted", corr_86, pred_86,
                patch_list=plist, patch_heads=labels, patch_pos=pred_86, patch_site="pred_pos",
            )
        )
    # Layer-0 source-position patching at src_b_pos (single heads + pair)
    for run_id, labels, refs in [
        ("patch_srcb_L0H0", ["L0H0"], [(0, 0)]),
        ("patch_srcb_L0H1", ["L0H1"], [(0, 1)]),
        ("patch_srcb_L0H2", ["L0H2"], [(0, 2)]),
        ("patch_srcb_L0H3", ["L0H3"], [(0, 3)]),
        ("patch_srcb_L0H0_L0H2", ["L0H0", "L0H2"], [(0, 0), (0, 2)]),
    ]:
        plist = [patch_spec(heads_clean_86, L, H, src_b_86) for L, H in refs]
        runs_86.append(
            make_run(
                model, run_id, "activation_patching", "corrupted", corr_86, pred_86,
                patch_list=plist, patch_heads=labels, patch_pos=src_b_86, patch_site="src_b_pos",
            )
        )
    # headScales reference runs: identity 1.0, 0.0, -1.0, 0.5, 2.0
    scale_specs = [
        ("scale_identity_all1", {f"L{L}H{H}": 1.0 for L in range(2) for H in range(4)}),
        ("scale_zero_L1H3", {"L1H3": 0.0}),
        ("scale_zero_L1H0", {"L1H0": 0.0}),
        ("scale_neg1_L1H3", {"L1H3": -1.0}),
        ("scale_half_L1H0", {"L1H0": 0.5}),
        ("scale_two_L1H3", {"L1H3": 2.0}),
        ("scale_mixed_three_heads", {"L0H0": 0.5, "L1H1": 2.0, "L1H3": -1.0}),
    ]
    for run_id, sc_map in scale_specs:
        parsed = {}
        for lbl, val in sc_map.items():
            L = int(lbl[1:2])
            H = int(lbl[3:4])
            parsed[(L, H)] = float(val)
        runs_86.append(
            make_run(
                model, run_id, "head_scales", "clean", tokens_86, pred_86,
                head_scales=parsed, head_scales_labels=sc_map,
            )
        )

    fixtures.append(
        {
            "fixture_id": "ext_induction_dev086_j2",
            "track": "induction",
            "source": "dev_ind",
            "source_index": 86,
            "j": 2,
            "length": len(tokens_86),
            "tokens_clean": tokens_86,
            "tokens_corrupted": corr_86,
            "pred_pos": pred_86,
            "target_pos": int(p86["target_pos"]),
            "target_tok": int(p86["target_tok"]),
            "src_a_pos": int(p86["src_a_pos"]),
            "src_b_pos": src_b_86,
            "runs": runs_86,
        }
    )

    # ---- Fixture B: test_ind[0] j=1 (T=25): H0/H3 patching + L0 source-pos patching ----
    tokens_t0 = list(t0["tokens_clean"])
    corr_t0 = list(t0["tokens_corrupted"])
    pred_t0 = int(t0["pred_pos"])
    src_b_t0 = int(t0["src_b_pos"])
    runs_t0 = [
        make_run(model, "baseline_clean", "baseline", "clean", tokens_t0, pred_t0),
        make_run(model, "corrupted", "corrupted", "corrupted", corr_t0, pred_t0),
    ]
    for run_id, labels, refs in [
        ("patch_pred_H0", ["L1H0"], [(1, 0)]),
        ("patch_pred_H3", ["L1H3"], [(1, 3)]),
        ("patch_pred_H0_H3", ["L1H0", "L1H3"], [(1, 0), (1, 3)]),
    ]:
        plist = [patch_spec(heads_clean_t0, L, H, pred_t0) for L, H in refs]
        runs_t0.append(
            make_run(
                model, run_id, "activation_patching", "corrupted", corr_t0, pred_t0,
                patch_list=plist, patch_heads=labels, patch_pos=pred_t0, patch_site="pred_pos",
            )
        )
    for run_id, labels, refs in [
        ("patch_srcb_L0H0", ["L0H0"], [(0, 0)]),
        ("patch_srcb_L0H2", ["L0H2"], [(0, 2)]),
    ]:
        plist = [patch_spec(heads_clean_t0, L, H, src_b_t0) for L, H in refs]
        runs_t0.append(
            make_run(
                model, run_id, "activation_patching", "corrupted", corr_t0, pred_t0,
                patch_list=plist, patch_heads=labels, patch_pos=src_b_t0, patch_site="src_b_pos",
            )
        )
    fixtures.append(
        {
            "fixture_id": "ext_induction_test000_j1",
            "track": "induction",
            "source": "test_ind",
            "source_index": 0,
            "j": 1,
            "length": len(tokens_t0),
            "tokens_clean": tokens_t0,
            "tokens_corrupted": corr_t0,
            "pred_pos": pred_t0,
            "target_pos": int(t0["target_pos"]),
            "target_tok": int(t0["target_tok"]),
            "src_a_pos": int(t0["src_a_pos"]),
            "src_b_pos": src_b_t0,
            "runs": runs_t0,
        }
    )

    # ---- Fixture C: short prefix T=11 (dev086 prefix through pred_pos=10) ----
    prefix_11 = tokens_86[:11]
    assert len(prefix_11) == 11
    runs_11 = [make_run(model, "baseline_clean", "baseline", "clean", prefix_11, 10)]
    for L in range(2):
        for H in range(4):
            lbl = f"L{L}H{H}"
            runs_11.append(
                make_run(
                    model, f"zero_{lbl}", "zero_ablation", "clean", prefix_11, 10,
                    zero_heads={(L, H)}, zero_labels=[lbl],
                )
            )
    fixtures.append(
        {
            "fixture_id": "ext_short_prefix_T11",
            "track": "induction_prefix",
            "source": "dev_ind",
            "source_index": 86,
            "j": 2,
            "length": 11,
            "tokens_clean": prefix_11,
            "tokens_corrupted": None,
            "pred_pos": 10,
            "target_pos": int(p86["target_pos"]),
            "target_tok": int(p86["target_tok"]),
            "src_a_pos": None,
            "src_b_pos": None,
            "runs": runs_11,
        }
    )

    # ---- Fixtures D/E: boundary lengths T=24 and T=32 (control sequences) ----
    for target_len in (24, 32):
        row = next(r for r in controls if len(r["tokens"]) == target_len)
        toks = list(row["tokens"])
        assert len(toks) == target_len
        pred_pos = target_len - 2
        target_tok = rule[toks[pred_pos]]
        runs_b = [make_run(model, "baseline_clean", "baseline", "clean", toks, pred_pos)]
        for L in range(2):
            for H in range(4):
                lbl = f"L{L}H{H}"
                runs_b.append(
                    make_run(
                        model, f"zero_{lbl}", "zero_ablation", "clean", toks, pred_pos,
                        zero_heads={(L, H)}, zero_labels=[lbl],
                    )
                )
        fixtures.append(
            {
                "fixture_id": f"ext_boundary_T{target_len}",
                "track": "control_boundary",
                "source": "control_exhaustive_288",
                "control_id": row["control_id"],
                "length": target_len,
                "tokens_clean": toks,
                "tokens_corrupted": None,
                "pred_pos": pred_pos,
                "target_pos": pred_pos + 1,
                "target_tok": target_tok,
                "src_a_pos": None,
                "src_b_pos": None,
                "runs": runs_b,
            }
        )

    return {
        "schema_version": 1,
        "description": (
            "PyTorch CPU FP32 reference for extended memory-brain parity: 8 single-head "
            "zero ablations, cross-layer L0H0+L1H3, headScales (identity 1.0, 0.0, -1.0, "
            "0.5, 2.0), H0/H3 single+dual activation patching, Layer-0 source-position "
            "patching at src_b_pos, and boundary lengths T=11 / 24 / 32. Original 30-run "
            "memory fixture under web/public/assets/parity_fixtures.json is left untouched."
        ),
        "reference": {
            "runtime": "PyTorch CPU FP32",
            "torch_version": torch.__version__,
            "torch_num_threads": int(torch.get_num_threads()),
            "dtype": "float32",
            "explicit_matmul": True,
            "fused_attention": False,
            "float_rounding_decimals": ROUND_DECIMALS,
            "checkpoint": "checkpoints/model.pt",
            "checkpoint_sha256": sha256_file(MEMORY_CKPT),
        },
        "tolerance": {
            "hard_max_abs_logit": 1e-4,
            "target_stretch_max_abs_logit": 1e-5,
            "probs_max_abs": 1e-4,
            "attention_max_abs": 1e-4,
            "top1_exact": True,
        },
        "fixtures": fixtures,
    }


def main() -> None:
    torch.set_num_threads(1)
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)

    clock_fixture = build_clock_fixture()
    clock_path = FIXTURE_DIR / "clock_math_parity.json"
    clock_path.write_text(json.dumps(clock_fixture, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    n_clock_conditions = 1 + 1 + 4
    print(f"[fixtures] clock_math_parity.json = {clock_path.stat().st_size:,} bytes "
          f"({len(clock_fixture['problems'])} problems x {n_clock_conditions} conditions)")

    mem_fixture = build_memory_ext_fixture()
    mem_path = FIXTURE_DIR / "memory_brain_ext_parity.json"
    mem_path.write_text(json.dumps(mem_fixture, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    n_runs = sum(len(f["runs"]) for f in mem_fixture["fixtures"])
    print(f"[fixtures] memory_brain_ext_parity.json = {mem_path.stat().st_size:,} bytes "
          f"({len(mem_fixture['fixtures'])} fixtures, {n_runs} runs)")
    for f in mem_fixture["fixtures"]:
        print(f"           - {f['fixture_id']} len={f['length']} runs={len(f['runs'])}")


if __name__ == "__main__":
    main()
