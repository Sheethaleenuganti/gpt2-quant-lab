"""Evaluate mixed-precision variants on WikiText-2 validation split (first 30 windows).

Variants:
  fp32: Baseline FP32
  V3:   Naive W8A8
  B:    SmoothQuant only c_attn and c_fc (alpha=0.5)
  F:    Naive W8A8 with blocks 2 and 11 kept in FP32
  G:    Variant B with blocks 2 and 11 kept in FP32

Saves results to results/mixed_precision_validation.json and prints a comparison table.
"""
from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from quantlens.eval.outliers import collect_activation_stats
from quantlens.eval.perplexity import load_wikitext2_tokens, perplexity
from quantlens.quant.act import quantize_model_w8a8
from quantlens.quant.smooth import quantize_model_smooth
from quantlens.weights import load_pretrained

RESULTS = Path(__file__).resolve().parent.parent / "results"


def weight_bytes(model) -> int:
    """Count bytes across parameters AND buffers (captures int8 QuantLinear buffers)."""
    return (
        sum(p.numel() * p.element_size() for p in model.parameters())
        + sum(b.numel() * b.element_size() for b in model.buffers() if b is not None)
    )


def main():
    torch.manual_seed(0)

    # 1. Load data
    val_tokens = load_wikitext2_tokens("validation")
    train_tokens = load_wikitext2_tokens("train")[:, :2048]

    # 2. Base model & calibration stats
    base_model = load_pretrained("gpt2")
    stats = collect_activation_stats(base_model, train_tokens, max_tokens=1024)

    # 3. Build models
    m_fp32 = base_model
    m_v3 = quantize_model_w8a8(base_model)
    m_B = quantize_model_smooth(base_model, stats, alpha=0.5, smooth_layers=("c_attn", "c_fc"))

    # Variant F: Naive W8A8 with blocks 2 and 11 in FP32
    m_F = copy.deepcopy(m_v3)
    m_F.h[2] = copy.deepcopy(base_model.h[2])
    m_F.h[11] = copy.deepcopy(base_model.h[11])

    # Variant G: Variant B with blocks 2 and 11 in FP32
    m_G = copy.deepcopy(m_B)
    m_G.h[2] = copy.deepcopy(base_model.h[2])
    m_G.h[11] = copy.deepcopy(base_model.h[11])

    max_len = 1024
    stride = 512
    max_windows = 30

    models = [
        ("fp32", "Baseline (FP32)", m_fp32),
        ("V3", "Naive W8A8", m_v3),
        ("B", "Variant B (c_attn & c_fc smoothed, alpha 0.5)", m_B),
        ("F", "Mixed W8A8 (blocks 2 & 11 in FP32)", m_F),
        ("G", "Mixed Variant B (blocks 2 & 11 in FP32)", m_G),
    ]

    print("\n--- Running Mixed-Precision Evaluations (WikiText-2 validation, 30 windows) ---", flush=True)
    table = []
    fp32_ppl = None
    fp32_bytes = weight_bytes(base_model)

    for key, desc, model in models:
        ppl = perplexity(model, val_tokens, max_len, stride, max_windows, progress=False)["perplexity"]
        w_bytes = weight_bytes(model)
        if key == "fp32":
            fp32_ppl = ppl

        delta_ppl = ppl - fp32_ppl if fp32_ppl is not None else 0.0
        mem_reduction = (1.0 - w_bytes / fp32_bytes) * 100.0

        print(f"Evaluated {key:<4}: ppl={ppl:8.4f} (delta={delta_ppl:+7.4f}), memory={w_bytes/1e6:6.1f} MB (-{mem_reduction:4.1f}%)", flush=True)
        table.append({
            "variant": key,
            "description": desc,
            "perplexity": ppl,
            "delta_ppl": delta_ppl,
            "weight_bytes": w_bytes,
            "memory_mb": round(w_bytes / 1e6, 2),
            "memory_reduction_pct": round(mem_reduction, 2),
        })

    # Save to results/mixed_precision_validation.json
    out_json = {
        "validation_perplexity": {row["variant"]: row["perplexity"] for row in table},
        "weight_bytes": {row["variant"]: row["weight_bytes"] for row in table},
        "variants": table,
        "max_windows": max_windows,
        "split": "validation",
        "stride": stride,
        "max_length": max_len,
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "mixed_precision_validation.json"
    out_path.write_text(json.dumps(out_json, indent=2))
    print(f"\nSaved results to {out_path}")

    # Print Table
    print("\n" + "=" * 95)
    print("Mixed-Precision Validation Perplexity & Memory (WikiText-2, first 30 windows)")
    print("=" * 95)
    print(f"{'Variant':<8} | {'Perplexity':<12} | {'Δ vs FP32':<10} | {'Memory (MB)':<12} | {'Reduction':<10} | {'Description'}")
    print("-" * 95)
    for row in table:
        print(
            f"{row['variant']:<8} | {row['perplexity']:<12.4f} | {row['delta_ppl']:<+10.4f} | "
            f"{row['memory_mb']:<12.1f} | {row['memory_reduction_pct']:>8.1f}% | {row['description']}"
        )


if __name__ == "__main__":
    main()

