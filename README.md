# TriageGate: Zero-Bypass Priority Scheduling and Dynamic Batching for Prompt-Injection Detection

A lightweight, CPU-friendly **zero-bypass scheduling framework** for prompt-injection detection.

Instead of letting a fast pre-filter **skip** deep inspection (which attackers can evade), **TriageGate** runs **100% of prompts** through the character-level Bidirectional LSTM—and gets its speed from **dynamic length-bucketed batching** and **risk-first priority queuing with anti-starvation aging**.

---

## Key Results

Evaluated on `neuralchemy/Prompt-injection-dataset` (4,391 prompts; 804 non-ASCII obfuscated) on CPU:

| Metric | Baseline | TriageGate | Change |
| :--- | :---: | :---: | :---: |
| **Attack Recall** (zero prompts skipped) | `0.9868` | **`0.9868`** | **0.00% loss** |
| **BiLSTM Latency** (mean ms/prompt) | `114.61 ms` (fixed 512-char) | **`34.65 ms`** | **3.31× faster** |
| **Padding Waste** | `79.8%` | **`13.5%`** | **−66.3 pts** |
| **Benign Wait p50** (60% attack flood) | `419.00 ms` (FIFO) | **`25.37 ms`** | **16.5× faster** |
| **Benign Wait p95** (30% attack, `λ=0.00025`) | `1023.06 ms` (FIFO) | **`167.48 ms`** | **6.1× faster** |
| **Layer-0 Scorer** (ROC-AUC / speed) | `0.6566` (regex) | **`0.9970` / `0.26 ms`** | **+0.34 AUC** |

![BiLSTM Inference Time and Wasted Padding Ratio](results/figures/fig1_padding_speedup.svg)

![Benign p50 and p95 Wait Time Across Attack Mixes](results/figures/fig2_queue_flood_latency.svg)

![Aging Factor Trade-Off Curve](results/figures/fig3_aging_tradeoff.svg)

---

## Repository Contents

- **`TriageGate_Paper.md`** — Draft research paper
- **`TriageGate_Report.md`** — Detailed technical benchmark report
- **`triagegate_benchmark.py`** — Reproducible 4-claim benchmark script
- **`generate_figures_and_sweep.py`** — Aging-factor sweep & vector SVG figure generator
- **`AI_prompt_injection_detection.ipynb`** — Original baseline BiLSTM notebook
- **`results/`** — Saved JSON/CSV metrics and SVG figures

---

## Reproduce Locally

```bash
# Run the full 4-claim benchmark (auto-downloads dataset & caches locally)
python triagegate_benchmark.py

# Regenerate the aging sweep CSV and SVG figures
python generate_figures_and_sweep.py
```

---

## License

MIT (or update with your preferred license before publishing).
