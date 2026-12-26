# PROGRESS (handoff file: read SPEC.md, then this file)

Repo: gpt2-quant-lab (Python package quantlens) | Env: Windows, PowerShell, .venv, CPU torch
Status: engine, experiments, diagnostics and figures complete. Writing and packaging remain.

## Completed
- P0 to P2: scaffold, model.py and weights.py (logits match Hugging Face), KV cache and generation (cached output equals uncached).
- P3: sliding-window perplexity on WikiText-2 (context 1024, stride 512, 561 windows).
- P4 to P6: int8 quantizers, naive W8A8, outlier statistics, SmoothQuant-style rescaling, per-block sensitivity, benchmark, figures, CI.
- Tests: pytest -m "not slow" -q gives 33 passed, 2 deselected.

## Test-set results (full run, 561 windows, file in results/)
V0 fp32 25.17 | V1 int8 per-tensor weights 28.69 | V2 int8 per-channel weights 25.19
V3 naive W8A8 35.75 | V4a smoothing on all four linears 110.77 | V4b paper-style smoothing (c_attn, c_fc only, alpha 0.5) 32.42
Weight memory: fp32 497,759,232 bytes; all quantized variants about 243 MB (about 51% smaller; embeddings stay fp32).

## Diagnostics
- Per-block sensitivity (first 100 test windows, baseline 27.32): W8A8 damage concentrated in block 2 (+3.27) and block 11 (+2.42); per-tensor weight damage concentrated in blocks 0 to 3.
- Validation split, first 30 windows: fp32 21.79, V3 30.62, A 89.07, B 27.86, C (alpha 0.3) 29.56, D 21.78, E 87.68, F 22.61, G 22.24.
  D shows weights are not the problem after smoothing; E shows activations are; smoothing the c_proj layers (A) fails; F and G keep blocks 2 and 11 in fp32 (memory reduction 42.6% instead of 51.1%).
- Outliers: channels 393 and 640 appear in the c_fc input top 10 of all 12 blocks; per-layer max/median ratios in results/smooth_diagnostics.json.

## Rules that still apply
- Every number in README, report or CV comes from a file in results/.
- Quantization is simulated (no int8 kernels): do not claim quantized speedups.
- F and G blocks were chosen from test-window sensitivity, so they are reported on validation only.
- V4a was the first implementation; V4b is the paper-faithful correction after validation diagnostics. Report both.

## Remaining
1. Audit reports/research_report.md and README.md against results/ (fix V1/V2 numbers, the clipping explanation, the H2 wording, add V4b, F, G).
2. Export the report to PDF and commit it.
3. Confirm CI is green on GitHub, then add the badge.
4. Fill the CV bullet from the final numbers.
Stretch (V5 int4) only after the report is final.
