"""Sanity check: with quantization switched off, smoothing must not change the model."""
import torch

import quantlens.quant.smooth as sm
from quantlens.eval.outliers import collect_activation_stats
from quantlens.eval.perplexity import load_wikitext2_tokens, perplexity
from quantlens.weights import load_pretrained

model = load_pretrained("gpt2")
tokens = load_wikitext2_tokens()
stats = collect_activation_stats(model, tokens[:, :2048], max_tokens=1024)

# Switch quantization off inside smooth.py: the quantizers become identity functions.
sm.quantize_per_channel = lambda w: (w, torch.ones(1))
sm.quantize_per_tensor = lambda x: (x, torch.ones(1))
sm.dequantize = lambda q, s: q

for alpha in (0.5, 0.75):
    smoothed = sm.quantize_model_smooth(model, stats, alpha=alpha)
    ids = tokens[:, 4096:4096 + 512]
    with torch.no_grad():
        diff = (model(ids) - smoothed(ids)).abs().max().item()
    print(f"alpha {alpha}: max abs logit difference {diff:.2e}")
    p0 = perplexity(model, tokens, 1024, 512, 3)["perplexity"]
    p1 = perplexity(smoothed, tokens, 1024, 512, 3)["perplexity"]
    print(f"  ppl original {p0:.4f}   ppl smoothed without quantization {p1:.4f}")