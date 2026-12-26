# GPT-2 Small Quantization Results

| Variant | Test perplexity | Weight MB | Reduction vs fp32 |
|---|---:|---:|---:|
| V0 (fp32) | 25.1701 | 497.76 | 0.00% |
| V1 (int8 per-tensor) | 28.6874 | 242.96 | 51.19% |
| V2 (int8 per-channel) | 25.1941 | 243.29 | 51.12% |
| V3 (naive W8A8) | 35.7506 | 243.29 | 51.12% |
| V4a (all four linears smoothed) | 110.7700 | 243.55 | 51.07% |
| V4b (paper-style) | 32.4244 | 243.55 | 51.07% |

Notes: Full WikiText-2 test split (561 windows, 287643 scored tokens, max length 1024, stride 512). Weight MB uses decimal megabytes (1 MB = 10^6 bytes) over parameters and buffers. All values are read directly from full-run JSON files in `results/`.
