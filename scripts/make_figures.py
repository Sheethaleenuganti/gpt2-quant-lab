"""Generate figures and results table strictly from full-run JSON files in results/.

Writes PNGs (dpi=200, Agg backend, plain style) to reports/figures/:
  1. fig1_perplexity_by_variant.png
  2. fig2_weight_memory.png
  3. fig3_block_sensitivity.png
  4. fig4_outlier_ratio.png
  5. fig5_validation_diagnostics.png
  6. fig6_throughput.png

Also writes reports/results_table.md.
Never reads *_partial.json or any JSON with partial=True.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
FIG_DIR = REPORTS / "figures"

plt.style.use("default")

DPI = 200
BYTES_PER_MB = 1_000_000

VARIANT_SPECS = [
    ("V0", "V0\nfp32", "v0_ppl.json"),
    ("V1", "V1\nper-tensor", "v1_ppl.json"),
    ("V2", "V2\nper-channel", "v2_ppl.json"),
    ("V3", "V3\nnaive W8A8", "v3_ppl.json"),
    ("V4a", "V4a\nall four linears\nsmoothed", "v4_alpha0.5_ppl.json"),
    ("V4b", "V4b\npaper-style", "v4b_alpha0.5_ppl.json"),
]

TABLE_LABELS = [
    ("V0 (fp32)", "v0_ppl.json"),
    ("V1 (int8 per-tensor)", "v1_ppl.json"),
    ("V2 (int8 per-channel)", "v2_ppl.json"),
    ("V3 (naive W8A8)", "v3_ppl.json"),
    ("V4a (all four linears smoothed)", "v4_alpha0.5_ppl.json"),
    ("V4b (paper-style)", "v4b_alpha0.5_ppl.json"),
]


def load_full_json(filename: str) -> dict | None:
    """Load a JSON file from results/, refusing partial files."""
    if filename.endswith("_partial.json"):
        print(f"Warning: skipping partial file {filename}")
        return None
    path = RESULTS / filename
    if not path.exists():
        print(f"Warning: missing {path}, skipping")
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("partial") is True:
        print(f"Warning: {path} is marked partial=True, skipping")
        return None
    return data


def _load_variant_records() -> list[tuple[str, str, dict]]:
    records = []
    for short, label, filename in VARIANT_SPECS:
        data = load_full_json(filename)
        if data is not None:
            records.append((short, label, data))
    return records


def fig1_perplexity_by_variant(records: list[tuple[str, str, dict]]) -> None:
    if not records:
        print("Warning: no full perplexity result files found, skipping fig1_perplexity_by_variant.png")
        return

    labels = [label for _, label, _ in records]
    ppls = [d["perplexity"] for _, _, d in records]
    n_windows = records[0][2].get("n_windows")
    max_len = records[0][2].get("max_length")
    stride = records[0][2].get("stride")

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, ppls)
    ax.set_ylabel("Perplexity (dimensionless, lower is better)")
    ax.set_xlabel("Quantization variant")
    ax.set_title("WikiText-2 test perplexity by variant")
    ax.set_ylim(0, max(ppls) * 1.15)
    ax.grid(axis="y", linestyle=":", linewidth=0.7)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, ppls):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(ppls) * 0.015,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    if n_windows is not None and max_len is not None and stride is not None:
        fig.text(
            0.5,
            0.01,
            f"WikiText-2 test split, {n_windows} sliding windows (max length {max_len} tokens, stride {stride} tokens).",
            ha="center",
            fontsize=8,
        )
        fig.tight_layout(rect=(0, 0.04, 1, 1))
    else:
        fig.tight_layout()

    out = FIG_DIR / "fig1_perplexity_by_variant.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print(f"Saved {out}")


def fig2_weight_memory(records: list[tuple[str, str, dict]]) -> None:
    if not records:
        print("Warning: no full perplexity result files found, skipping fig2_weight_memory.png")
        return

    labels = [label for _, label, _ in records]
    mbs = [d["weight_bytes"] / BYTES_PER_MB for _, _, d in records]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, mbs)
    ax.set_ylabel("Weight and buffer size (MB, 10^6 bytes)")
    ax.set_xlabel("Quantization variant")
    ax.set_title("GPT-2 small weight memory by variant")
    ax.set_ylim(0, max(mbs) * 1.15)
    ax.grid(axis="y", linestyle=":", linewidth=0.7)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, mbs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(mbs) * 0.015,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    out = FIG_DIR / "fig2_weight_memory.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print(f"Saved {out}")


def fig3_block_sensitivity() -> None:
    w8a8 = load_full_json("sensitivity_w8a8.json")
    w8pt = load_full_json("sensitivity_w8_per_tensor.json")
    if w8a8 is None or w8pt is None:
        print("Warning: missing sensitivity JSON file(s), skipping fig3_block_sensitivity.png")
        return

    blocks_a = sorted(w8a8["blocks"], key=lambda r: r["block"])
    blocks_w = sorted(w8pt["blocks"], key=lambda r: r["block"])
    max_windows = w8a8.get("max_windows")
    baseline = w8a8.get("baseline_ppl")

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(
        [r["block"] for r in blocks_a],
        [r["delta"] for r in blocks_a],
        marker="o",
        label="W8A8 (per-channel weights, per-tensor acts)",
    )
    ax.plot(
        [r["block"] for r in blocks_w],
        [r["delta"] for r in blocks_w],
        marker="s",
        label="Weight-only int8 (per-tensor)",
    )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks([r["block"] for r in blocks_a])
    ax.set_xlabel("Transformer block index")
    ax.set_ylabel("Perplexity change vs fp32 baseline (Δ ppl)")
    ax.set_title("Per-block quantization sensitivity")
    ax.grid(True, linestyle=":", linewidth=0.7)
    ax.legend()

    caption = f"First {max_windows} test windows"
    if baseline is not None:
        caption += f" (fp32 baseline perplexity = {baseline:.2f})."
    else:
        caption += "."
    fig.text(0.5, 0.01, caption, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    out = FIG_DIR / "fig3_block_sensitivity.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print(f"Saved {out}")


def fig4_outlier_ratio() -> None:
    diag = load_full_json("smooth_diagnostics.json")
    if diag is None or "train_activation_outliers" not in diag:
        print("Warning: missing smooth_diagnostics.json or train_activation_outliers, skipping fig4_outlier_ratio.png")
        return

    rows = diag["train_activation_outliers"]
    layer_order = ("c_attn", "c_proj_attn", "c_fc", "c_proj_mlp")
    markers = {"c_attn": "o", "c_proj_attn": "s", "c_fc": "^", "c_proj_mlp": "d"}

    by_layer: dict[str, list[tuple[int, float]]] = {name: [] for name in layer_order}
    for row in rows:
        layer = row["layer"]
        if layer in by_layer:
            by_layer[layer].append((row["block"], row["ratio"]))

    fig, ax = plt.subplots(figsize=(8.5, 5))
    all_blocks = set()
    for layer in layer_order:
        pts = sorted(by_layer[layer], key=lambda p: p[0])
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        all_blocks.update(xs)
        ax.plot(xs, ys, marker=markers[layer], label=layer)

    ax.set_yscale("log")
    ax.set_xticks(sorted(all_blocks))
    ax.set_xlabel("Transformer block index")
    ax.set_ylabel("Activation outlier ratio (max / median channel max, log scale)")
    ax.set_title("Activation outlier ratio by block and linear layer")
    ax.grid(True, which="both", linestyle=":", linewidth=0.7)
    ax.legend()
    fig.text(
        0.5,
        0.01,
        "Computed on WikiText-2 train-split calibration activations before smoothing (48 linear layers).",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    out = FIG_DIR / "fig4_outlier_ratio.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print(f"Saved {out}")


def fig5_validation_diagnostics() -> None:
    diag = load_full_json("smooth_diagnostics.json")
    mixed = load_full_json("mixed_precision_validation.json")
    if diag is None or mixed is None:
        print("Warning: missing smooth_diagnostics.json or mixed_precision_validation.json, skipping fig5_validation_diagnostics.png")
        return

    diag_ppl = diag.get("validation_perplexity", {})
    mixed_ppl = mixed.get("validation_perplexity", {})

    items: list[tuple[str, float]] = []
    for key in ("fp32", "V3", "A", "B", "C", "D", "E"):
        if key in diag_ppl:
            items.append((key, diag_ppl[key]))
    for key in ("F", "G"):
        if key in mixed_ppl:
            items.append((key, mixed_ppl[key]))

    if not items:
        print("Warning: no validation diagnostic perplexity entries found, skipping fig5_validation_diagnostics.png")
        return

    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    max_windows = diag.get("max_windows")

    fig, ax = plt.subplots(figsize=(9.5, 5))
    bars = ax.bar(labels, vals)
    ax.set_xlabel("Diagnostic variant")
    ax.set_ylabel("Perplexity (dimensionless, lower is better)")
    ax.set_title("Validation split")
    ax.set_ylim(0, max(vals) * 1.15)
    ax.grid(axis="y", linestyle=":", linewidth=0.7)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(vals) * 0.015,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    caption = (
        f"WikiText-2 validation split, first {max_windows} windows. "
        "A–E from smooth_diagnostics.json; F–G (blocks 2 & 11 kept in fp32) from mixed_precision_validation.json."
    )
    fig.text(0.5, 0.01, caption, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    out = FIG_DIR / "fig5_validation_diagnostics.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print(f"Saved {out}")


def fig6_throughput() -> None:
    bench_files = [f"bench_v{i}.json" for i in range(5)]
    loaded = []
    for fn in bench_files:
        data = load_full_json(fn)
        if data is not None:
            loaded.append(data)

    if not loaded:
        print("Warning: no bench_v*.json files found, skipping fig6_throughput.png")
        return

    fig, ax = plt.subplots(figsize=(9, 5.5))
    all_contexts = set()
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for idx, data in enumerate(loaded):
        variant = data["variant"]
        color = color_cycle[idx % len(color_cycle)]
        rows = data.get("rows", [])

        cached = sorted((r["context_len"], r["tokens_per_sec"]) for r in rows if r["use_cache"])
        uncached = sorted((r["context_len"], r["tokens_per_sec"]) for r in rows if not r["use_cache"])

        if cached:
            xs, ys = zip(*cached)
            all_contexts.update(xs)
            ax.plot(xs, ys, linestyle="-", marker="o", color=color, label=f"{variant.upper()} (KV cache)")
        if uncached:
            xs, ys = zip(*uncached)
            all_contexts.update(xs)
            ax.plot(xs, ys, linestyle="--", marker="x", color=color, label=f"{variant.upper()} (no cache)")

    ax.set_yscale("log")
    ax.set_xticks(sorted(all_contexts))
    ax.set_xlabel("Context length (tokens)")
    ax.set_ylabel("Generation throughput (tokens / s, log scale)")
    ax.set_title("CPU generation throughput vs context length")
    ax.grid(True, which="both", linestyle=":", linewidth=0.7)
    ax.legend(ncol=2, fontsize=8)
    fig.text(
        0.5,
        0.01,
        "Solid lines: with KV cache. Dashed lines: without KV cache. Median over runs from results/bench_v0.json–bench_v4.json.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    out = FIG_DIR / "fig6_throughput.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print(f"Saved {out}")


def write_results_table() -> None:
    loaded = []
    for label, filename in TABLE_LABELS:
        data = load_full_json(filename)
        if data is not None:
            loaded.append((label, filename, data))

    if not loaded:
        print("Warning: no full perplexity result files found, skipping reports/results_table.md")
        return

    fp32_bytes = None
    for _, filename, data in loaded:
        if filename == "v0_ppl.json":
            fp32_bytes = data["weight_bytes"]
            break

    lines = [
        "# GPT-2 Small Quantization Results",
        "",
        "| Variant | Test perplexity | Weight MB | Reduction vs fp32 |",
        "|---|---:|---:|---:|",
    ]
    for label, _, data in loaded:
        ppl = data["perplexity"]
        wb = data["weight_bytes"]
        mb = wb / BYTES_PER_MB
        if fp32_bytes is not None:
            reduction = (1.0 - wb / fp32_bytes) * 100.0
            red_str = f"{reduction:.2f}%"
        else:
            red_str = "n/a"
        lines.append(f"| {label} | {ppl:.4f} | {mb:.2f} | {red_str} |")

    n_windows = loaded[0][2].get("n_windows")
    n_tokens = loaded[0][2].get("n_tokens")
    max_len = loaded[0][2].get("max_length")
    stride = loaded[0][2].get("stride")
    lines.extend([
        "",
        f"Notes: Full WikiText-2 test split ({n_windows} windows, {n_tokens} scored tokens, max length {max_len}, stride {stride}). "
        "Weight MB uses decimal megabytes (1 MB = 10^6 bytes) over parameters and buffers. "
        "All values are read directly from full-run JSON files in `results/`.",
        "",
    ])

    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "results_table.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {out}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    records = _load_variant_records()
    fig1_perplexity_by_variant(records)
    fig2_weight_memory(records)
    fig3_block_sensitivity()
    fig4_outlier_ratio()
    fig5_validation_diagnostics()
    fig6_throughput()
    write_results_table()


if __name__ == "__main__":
    main()
