"""Per-block sensitivity: quantize ONE transformer block at a time, compare with fp32.
Usage: python scripts/run_sensitivity.py --mode w8a8 [--max-windows 100]
Modes: w8a8 (per-channel int8 weights + dynamic per-tensor int8 activations),
       w8_per_tensor (weight-only int8, one scale per matrix)."""
from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from quantlens.eval.perplexity import load_wikitext2_tokens, perplexity
from quantlens.quant.act import W8A8Linear
from quantlens.quant.int8 import dequantize, quantize_per_tensor
from quantlens.weights import load_pretrained

RESULTS = Path(__file__).resolve().parent.parent / "results"


def quantize_one_block(model, i: int, mode: str):
    m = copy.deepcopy(model)
    block = m.h[i]
    if mode == "w8a8":
        block.attn.c_attn = W8A8Linear(block.attn.c_attn)
        block.attn.c_proj = W8A8Linear(block.attn.c_proj)
        block.mlp.c_fc = W8A8Linear(block.mlp.c_fc)
        block.mlp.c_proj = W8A8Linear(block.mlp.c_proj)
    else:  # w8_per_tensor: round-trip each weight matrix through int8 with one scale
        with torch.no_grad():
            for lin in (block.attn.c_attn, block.attn.c_proj, block.mlp.c_fc, block.mlp.c_proj):
                q, s = quantize_per_tensor(lin.weight.data)
                lin.weight.data = dequantize(q, s)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["w8a8", "w8_per_tensor"], default="w8a8")
    ap.add_argument("--max-windows", type=int, default=100)
    args = ap.parse_args()

    torch.manual_seed(0)
    tokens = load_wikitext2_tokens()
    base = load_pretrained("gpt2")
    baseline = perplexity(base, tokens, 1024, 512, args.max_windows)["perplexity"]
    print(f"baseline fp32 ppl on first {args.max_windows} windows: {baseline:.4f}", flush=True)

    rows = []
    for i in range(len(base.h)):
        m = quantize_one_block(base, i, args.mode)
        p = perplexity(m, tokens, 1024, 512, args.max_windows)["perplexity"]
        rows.append({"block": i, "perplexity": p, "delta": p - baseline})
        print(f"block {i}: ppl {p:.4f}  delta {p - baseline:+.4f}", flush=True)
        del m

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"sensitivity_{args.mode}.json"
    out.write_text(json.dumps({
        "mode": args.mode,
        "max_windows": args.max_windows,
        "baseline_ppl": baseline,
        "blocks": rows,
        "torch_version": torch.__version__,
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()