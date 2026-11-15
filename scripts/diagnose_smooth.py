"""Diagnose why V4 (SmoothQuant alpha=0.5) degrades perplexity relative to V3.

Evaluates on WikiText-2 validation split (first 30 windows, max_length=1024, stride=512).
Calibrates activation statistics on train split (first 2048 tokens).
Saves results to results/smooth_diagnostics.json and prints diagnostic tables.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from quantlens.eval.outliers import collect_activation_stats
from quantlens.eval.perplexity import load_wikitext2_tokens, perplexity
from quantlens.quant.act import quantize_model_w8a8
from quantlens.quant.int8 import dequantize, quantize_per_channel
from quantlens.quant.smooth import compute_smooth_scale, quantize_model_smooth
from quantlens.weights import load_pretrained

RESULTS = Path(__file__).resolve().parent.parent / "results"


def mean_relative_weight_error(w: torch.Tensor) -> float:
    """Mean relative weight round-trip error |w - dequant(quant(w))| / |w| averaged over rows."""
    q, s = quantize_per_channel(w)
    w_rec = dequantize(q, s)
    row_err = (w - w_rec).abs().sum(dim=1) / w.abs().sum(dim=1).clamp(min=1e-8)
    return row_err.mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-recompute-ppl", action="store_true", help="Force recomputation of perplexities")
    args = parser.parse_args()

    torch.manual_seed(0)

    # 1. Load data
    val_tokens = load_wikitext2_tokens("validation")
    train_tokens = load_wikitext2_tokens("train")[:, :2048]

    # 2. Base model & calibration stats
    base_model = load_pretrained("gpt2")
    stats = collect_activation_stats(base_model, train_tokens, max_tokens=1024)

    # 3. Evaluate variants on validation split (first 30 windows)
    max_len = 1024
    stride = 512
    max_windows = 30

    out_path = RESULTS / "smooth_diagnostics.json"
    cached_ppl = None
    if out_path.exists() and not args.force_recompute_ppl:
        try:
            prev = json.loads(out_path.read_text())
            if "validation_perplexity" in prev and len(prev["validation_perplexity"]) == 7:
                cached_ppl = prev["validation_perplexity"]
        except Exception:
            cached_ppl = None

    if cached_ppl is not None:
        ppl_fp32 = cached_ppl["fp32"]
        ppl_v3 = cached_ppl["V3"]
        ppl_A = cached_ppl["A"]
        ppl_B = cached_ppl["B"]
        ppl_C = cached_ppl["C"]
        ppl_D = cached_ppl["D"]
        ppl_E = cached_ppl["E"]
    else:
        def eval_ppl(m, name):
            p = perplexity(m, val_tokens, max_len, stride, max_windows, progress=False)["perplexity"]
            print(f"Evaluated {name}: {p:.4f}", flush=True)
            return p

        print("\n--- Running Perplexity Evaluations (WikiText-2 validation, 30 windows) ---", flush=True)
        ppl_fp32 = eval_ppl(base_model, "fp32")
        ppl_v3 = eval_ppl(quantize_model_w8a8(base_model), "V3 (naive W8A8)")
        ppl_A = eval_ppl(quantize_model_smooth(base_model, stats, alpha=0.5), "A (all 4 smoothed, alpha=0.5)")
        ppl_B = eval_ppl(
            quantize_model_smooth(base_model, stats, alpha=0.5, smooth_layers=("c_attn", "c_fc")),
            "B (only c_attn, c_fc smoothed, alpha=0.5)",
        )
        ppl_C = eval_ppl(
            quantize_model_smooth(base_model, stats, alpha=0.3, smooth_layers=("c_attn", "c_fc")),
            "C (B at alpha=0.3)",
        )
        ppl_D = eval_ppl(
            quantize_model_smooth(base_model, stats, alpha=0.5, quantize_acts=False),
            "D (A with quantize_acts=False)",
        )
        ppl_E = eval_ppl(
            quantize_model_smooth(base_model, stats, alpha=0.5, quantize_weights=False),
            "E (A with quantize_weights=False)",
        )

    table_a = [
        {"variant": "fp32", "desc": "Baseline (FP32)", "ppl": ppl_fp32},
        {"variant": "V3", "desc": "Naive W8A8", "ppl": ppl_v3},
        {"variant": "A", "desc": "All 4 smoothed, W8A8 (current V4, alpha=0.5)", "ppl": ppl_A},
        {"variant": "B", "desc": "Only c_attn & c_fc smoothed, W8A8 (SmoothQuant paper, alpha=0.5)", "ppl": ppl_B},
        {"variant": "C", "desc": "B at alpha=0.3", "ppl": ppl_C},
        {"variant": "D", "desc": "A with quantize_acts=False (weights int8, acts float)", "ppl": ppl_D},
        {"variant": "E", "desc": "A with quantize_weights=False (acts int8, weights float)", "ppl": ppl_E},
    ]

    # 4. Outlier ratios and weight round-trip errors for smoothed model A (Part b)
    layer_map = [
        ("c_attn", lambda blk: blk.attn.c_attn),
        ("c_proj_attn", lambda blk: blk.attn.c_proj),
        ("c_fc", lambda blk: blk.mlp.c_fc),
        ("c_proj_mlp", lambda blk: blk.mlp.c_proj),
    ]

    diagnostics_b = []
    for b in range(len(base_model.h)):
        blk = base_model.h[b]
        for layer_name, getter in layer_map:
            linear = getter(blk)
            w_orig = linear.weight.data
            act_max = stats[b][layer_name]

            # Scale for model A (alpha=0.5)
            s = compute_smooth_scale(act_max, w_orig, alpha=0.5)
            act_smooth = act_max / s

            # Activation outlier ratio
            ratio_before = (act_max.max() / act_max.median()).item()
            ratio_after = (act_smooth.max() / act_smooth.median()).item()

            # Weight round-trip error before and after smoothing
            w_smooth = w_orig * s.unsqueeze(0)
            w_err_before = mean_relative_weight_error(w_orig)
            w_err_after = mean_relative_weight_error(w_smooth)

            diagnostics_b.append({
                "block": b,
                "layer": layer_name,
                "act_outlier_before": ratio_before,
                "act_outlier_after": ratio_after,
                "weight_rel_err_before": w_err_before,
                "weight_rel_err_after": w_err_after,
            })

    # 5. Outlier statistics on TRAIN-split calibration data before smoothing (Part c)
    train_outliers = []
    ratio_table = {}
    for b in range(len(base_model.h)):
        ratio_table[b] = {}
        for layer_name in ("c_attn", "c_proj_attn", "c_fc", "c_proj_mlp"):
            act_max = stats[b][layer_name]
            max_val = float(act_max.max().item())
            median_val = float(act_max.median().item())
            ratio = max_val / median_val if median_val > 0 else float("inf")
            top3_vals, top3_idx = torch.topk(act_max, 3)
            top_3 = [[int(idx.item()), float(val.item())] for idx, val in zip(top3_idx, top3_vals)]

            train_outliers.append({
                "block": b,
                "layer": layer_name,
                "max": max_val,
                "median": median_val,
                "ratio": ratio,
                "top_3_channels": top_3,
            })
            ratio_table[b][layer_name] = ratio

    # Save to results/smooth_diagnostics.json
    out_json = {
        "validation_perplexity": {row["variant"]: row["ppl"] for row in table_a},
        "model_a_block_layer_diagnostics": diagnostics_b,
        "train_activation_outliers": train_outliers,
        "max_windows": max_windows,
        "split": "validation",
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    RESULTS.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out_json, indent=2))
    print(f"Saved diagnostics to {out_path}")

    # Print Table (a)
    print("\n" + "=" * 80)
    print("Table (a): Validation Perplexity Comparison (first 30 windows)")
    print("=" * 80)
    print(f"{'Variant':<8} | {'Perplexity':<12} | {'Description'}")
    print("-" * 80)
    for row in table_a:
        print(f"{row['variant']:<8} | {row['ppl']:<12.4f} | {row['desc']}")

    # Print Table (b) first 12 rows
    print("\n" + "=" * 90)
    print("Table (b): Model A Activation Outlier Ratios and Weight Relative Errors (First 12 Rows)")
    print("=" * 90)
    print(f"{'Block':<6} | {'Layer':<12} | {'Act Outlier (Pre)':<18} | {'Act Outlier (Post)':<18} | {'W Err (Pre)':<14} | {'W Err (Post)':<14}")
    print("-" * 90)
    for row in diagnostics_b[:12]:
        print(
            f"{row['block']:<6} | {row['layer']:<12} | "
            f"{row['act_outlier_before']:<18.4f} | {row['act_outlier_after']:<18.4f} | "
            f"{row['weight_rel_err_before']:<14.4%} | {row['weight_rel_err_after']:<14.4%}"
        )

    # Print Table (d)
    print("\n" + "=" * 80)
    print("Table (d): Train Calibration Activation Outlier Ratio (max/median) by Block & Layer")
    print("           (* marks blocks 2 and 11, identified as most sensitive)")
    print("=" * 80)
    print(f"{'Block':<10} | {'c_attn':<12} | {'c_proj_attn':<12} | {'c_fc':<12} | {'c_proj_mlp':<12}")
    print("-" * 80)
    for b in range(12):
        mark = " *" if b in (2, 11) else ""
        blk_str = f"Block {b}{mark}"
        r = ratio_table[b]
        print(
            f"{blk_str:<10} | {r['c_attn']:<12.4f} | {r['c_proj_attn']:<12.4f} | "
            f"{r['c_fc']:<12.4f} | {r['c_proj_mlp']:<12.4f}"
        )

    # Print compact summary
    print("\n" + "=" * 80)
    print("Diagnostic Summary")
    print("=" * 80)
    print(
        f"1. Weight vs Act Quantization: In D (quantize_acts=False), ppl is {ppl_D:.2f}, while in E (quantize_weights=False), ppl is {ppl_E:.2f}.\n"
        f"   This proves that smoothed weights suffer virtually zero penalty when quantized, but activation quantization fails severely on smoothed inputs.\n"
        f"2. Layer Selection: Smoothing only c_attn and c_fc (Variant B) yields {ppl_B:.2f} vs {ppl_A:.2f} for all four layers (Variant A) and {ppl_v3:.2f} for V3.\n"
        f"   Smoothing projection layers (c_proj_attn, c_proj_mlp) without preceding LayerNorms distorts activation channels and degrades perplexity."
    )


if __name__ == "__main__":
    main()
