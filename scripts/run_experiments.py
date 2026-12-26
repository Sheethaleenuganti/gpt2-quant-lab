"""Run one experiment variant and save the result to results/. Usage:
python scripts/run_experiments.py --variant v0 [--max-windows 5]
python scripts/run_experiments.py --variant v4 --alpha 0.5"""
from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch

from quantlens.eval.perplexity import load_wikitext2_tokens, perplexity
from quantlens.quant.int8 import quantize_model
from quantlens.weights import load_pretrained

RESULTS = Path(__file__).resolve().parent.parent / "results"


def _v3(args=None):
    from quantlens.quant.act import quantize_model_w8a8
    return quantize_model_w8a8(load_pretrained("gpt2"))


def _v4(args=None):
    from quantlens.eval.outliers import collect_activation_stats
    from quantlens.quant.smooth import quantize_model_smooth
    alpha = getattr(args, "alpha", 0.5) if args is not None else 0.5
    model = load_pretrained("gpt2")
    # Calibrate on the TRAIN split, never on the test text used for evaluation.
    calib = load_wikitext2_tokens("train")[:, :2048]
    stats = collect_activation_stats(model, calib, max_tokens=1024)
    return quantize_model_smooth(model, stats, alpha=alpha)


def _v4b(args=None):
    from quantlens.eval.outliers import collect_activation_stats
    from quantlens.quant.smooth import quantize_model_smooth
    alpha = getattr(args, "alpha", 0.5) if args is not None else 0.5
    model = load_pretrained("gpt2")
    # Calibrate on the TRAIN split, never on the test text used for evaluation.
    calib = load_wikitext2_tokens("train")[:, :2048]
    stats = collect_activation_stats(model, calib, max_tokens=1024)
    return quantize_model_smooth(model, stats, alpha=alpha, smooth_layers=("c_attn", "c_fc"))


VARIANTS = {
    "v0": lambda a=None: load_pretrained("gpt2"),
    "v1": lambda a=None: quantize_model(load_pretrained("gpt2"), "per_tensor"),
    "v2": lambda a=None: quantize_model(load_pretrained("gpt2"), "per_channel"),
    "v3": _v3,
    "v4": _v4,
    "v4b": _v4b,
}


def weight_bytes(model) -> int:
    """Count bytes across parameters AND buffers (captures int8 QuantLinear buffers)."""
    return (
        sum(p.numel() * p.element_size() for p in model.parameters())
        + sum(b.numel() * b.element_size() for b in model.buffers() if b is not None)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=512)
    ap.add_argument("--max-windows", type=int, default=None, help="quick smoke test only")
    ap.add_argument("--alpha", type=float, default=0.5, help="SmoothQuant alpha (v4 only)")
    args = ap.parse_args()

    torch.manual_seed(0)
    model = VARIANTS[args.variant](args)
    tokens = load_wikitext2_tokens()
    print(f"{tokens.size(1)} tokens in WikiText-2 test", flush=True)

    res = perplexity(model, tokens, args.max_length, args.stride, args.max_windows)
    res.update({
        "variant": args.variant,
        "weight_bytes": weight_bytes(model),
        "total_test_tokens": tokens.size(1),
        "torch_version": torch.__version__,
        "python": platform.python_version(),
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "partial": args.max_windows is not None,
    })
    if args.variant in ("v4", "v4b"):
        res["alpha"] = args.alpha
        res["calibration"] = "WikiText-2 train split, first 2048 tokens"
    if args.variant == "v4b":
        res["smooth_layers"] = ["c_attn", "c_fc"]

    RESULTS.mkdir(exist_ok=True)
    suffix = "_partial" if args.max_windows is not None else ""
    name = f"{args.variant}_alpha{args.alpha}" if args.variant in ("v4", "v4b") else args.variant
    out = RESULTS / f"{name}_ppl{suffix}.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()