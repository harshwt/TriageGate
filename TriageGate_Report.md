# TriageGate Technical Benchmark & Experiment Report

**Title:** TriageGate: Zero-Bypass Priority Scheduling and Dynamic Batching for Prompt-Injection Detection  
**Date:** December 23, 2026  
**Workspace:** `c:\Users\Vishnu\Desktop\hpsp`  
**Primary Artifacts:**
- Baseline notebook: [AI_prompt_injection_detection.ipynb](file:///c:/Users/Vishnu/Desktop/hpsp/AI_prompt_injection_detection.ipynb)
- Benchmark script: [triagegate_benchmark.py](file:///c:/Users/Vishnu/Desktop/hpsp/triagegate_benchmark.py)
- Figures & aging sweep script: [generate_figures_and_sweep.py](file:///c:/Users/Vishnu/Desktop/hpsp/generate_figures_and_sweep.py)
- Raw JSON results: [triagegate_results.json](file:///c:/Users/Vishnu/Desktop/hpsp/results/triagegate_results.json)
- Aging sweep CSV: [aging_sweep_30pct.csv](file:///c:/Users/Vishnu/Desktop/hpsp/results/aging_sweep_30pct.csv)
- Cached model: [bilstm_stage1.keras](file:///c:/Users/Vishnu/Desktop/hpsp/models/bilstm_stage1.keras)

---

## 1. Executive Summary

TriageGate adds a lightweight Layer-0 risk scorer (`r ∈ [0, 1]`, classifying incoming prompts as *happy* for `r ≤ 0.5` or *sad* for `r > 0.5`) in front of a character-level Bidirectional LSTM (BiLSTM). **Crucially, TriageGate never skips the BiLSTM**: every incoming prompt undergoes full neural inspection, guaranteeing **zero bypass risk** and **zero recall loss**.

All performance gains come from two systems-level optimizations driven by Layer 0:
1. **Dynamic length-bucketed batching** (eliminating wasted zero-padding up to fixed 512-character padding), cutting mean CPU BiLSTM latency from **114.61 ms** to **34.06–34.65 ms/prompt** (**3.31×–3.37× speedup**).
2. **Risk-first priority queuing with aging** (`priority = r − λ · wait_ms`), protecting benign users during malicious traffic bursts. Under a **60% attack flood**, ascending-risk scheduling holds benign median wait at **25.37 ms** vs. **419.00 ms** for FIFO (**16.5× faster**). Tuning the aging factor to **`λ = 0.00025`** at 30% attack load achieves **benign p50 = 30.16 ms** (**7.6× vs. FIFO**) and **benign p95 = 167.48 ms** (**6.1× vs. FIFO**)—strictly beating un-aged scheduling on tail latency while bounding attack wait time.

---

## 2. Dataset & Environment

| Property | Value |
| :--- | :--- |
| **Dataset** | `neuralchemy/Prompt-injection-dataset` (`core/train-00000-of-00001.parquet`) |
| **Total rows** | 4,391 |
| **Train / Test split** | 3,512 / 879 (80/20 stratified, `random_state = 42`) |
| **Non-ASCII rows** | 804 (full-width Unicode, emojis, mixed scripts, obfuscation) |
| **Test sequence lengths** | Character-level, capped at fixed 512-character padding (79.8% padding waste under fixed padding) |
| **Stage-1 BiLSTM** | `Embedding(1407, 32, mask_zero=True) → BiLSTM(64) → Dropout(0.3) → Dense(1, sigmoid)` (94,817 params) |
| **Runtime** | Python 3.13.7, TensorFlow 2.20.0 (CPU-only, no GPU) |
| **Preprocessing fix** | Corrected `re.sub(r'<*.?>', " ", sent)` in original notebook to `re.sub(r'<.*?>', " ", sent)` |

---

## 3. Claim-to-Test Verification Matrix

| # | Claim | Test Performed | Key Metric | Status |
| :- | :--- | :--- | :--- | :---: |
| **1** | **Zero Bypass / Zero Recall Loss** | Compare `BiLSTM-only` vs. `TriageGate + BiLSTM` on identical 879-prompt test set (`thr = 0.3`). | `recall_delta = 0.000000`, `skipped = 0`, `max\|diff\| = 1.19e-07` | **PASS** |
| **2** | **Compute Speedup Without Skipping** | Measure wall-clock CPU inference: fixed `512` vs. dynamic length bucket vs. TriageGate risk+length bucket (`batch_size = 32`). | **3.31×–3.37× speedup**; padding waste **79.8% → 7.1–13.5%** | **PASS** |
| **3** | **Benign Latency Protection Under Floods** | Discrete-event queue simulation (`util = 0.92`, `N = 2,000`) at 10%, 30%, 60% attack ratios. | Benign p50: **9.5×–16.5× faster**; p95: **3.2×–8.9× faster** vs. FIFO | **PASS** |
| **4** | **Stronger Than Keyword Scoring** | Compare Regex/Keyword vs. TF-IDF+LogReg vs. TriageGate (TF-IDF + Unicode/entropy) on CPU. | ROC-AUC **0.9970** vs. **0.6566** (regex); **0.2610 ms/prompt** | **PASS** |

---

## 4. Detailed Experimental Results

### 4.1 Claim 4 — Layer-0 Scorer Comparison

| Scorer | ROC-AUC | Spearman ρ | Acc (@0.5) | Rec (@0.5) | Happy Share | Hard-Neg False "Sad" | Cost (ms/prompt) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Keyword / Regex Heuristic | 0.6566 | 0.3894 | 0.3970 | 0.0000 | 100.0% | 0.0% | 0.0582 |
| TF-IDF (word+char) + LogReg | 0.9965 | 0.8416 | 0.9625 | 0.9906 | 37.1% | 50.0% | 0.2237 |
| **TriageGate (TF-IDF + Unicode/Entropy)** | **0.9970** | **0.8424** | **0.9761** | **0.9906** | **38.5%** | **50.0%** | **0.2610** |

**Key Engineering Finding (Why Zero-Bypass Matters):**  
Even with a 0.9970 ROC-AUC, Layer 0 misclassifies **50.0%** of benign `hard_negative` prompts (e.g., legitimate DevOps/API queries containing words like *"execute"* or *"bypass"*) as "sad" (`r > 0.5`). If TriageGate auto-blocked sad prompts or skipped the BiLSTM for happy prompts, benign false-positive friction or adversarial bypass risk would rise sharply. Routing **all** prompts through the BiLSTM resolves this cleanly.

---

### 4.2 Claim 1 — Zero-Bypass Verification (Stage-1 BiLSTM, 5 Epochs)

Training summary (CPU, `batch_size = 32`, `validation_split = 0.2`, 125.3 s total):
- Epoch 1: `acc = 0.7586`, `val_acc = 0.8791`, `val_loss = 0.2740`
- Epoch 5: `acc = 0.9523`, `val_acc = 0.9673`, `val_loss = 0.1195` (vs. 10-epoch original notebook: `val_acc = 0.9616`, `val_loss = 0.1371`)

| Pipeline (threshold = `0.3`) | Accuracy | Precision | Recall | F1 | Skipped | Max Prob \|Diff\| |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BiLSTM-only` (Fixed 512) | 0.9613 | 0.9509 | **0.9868** | 0.9685 | 0 | — |
| `TriageGate + BiLSTM` (Risk + Length) | 0.9613 | 0.9509 | **0.9868** | 0.9685 | **0** | `1.19e-07` |

---

### 4.3 Claim 2 — Dynamic Batch Padding Speedup

![BiLSTM Inference Time and Wasted Padding Ratio](results/figures/fig1_padding_speedup.svg)

| Strategy | Total Time (879 prompts) | Mean ms / Prompt | Throughput (prompts/s) | Padding Waste (%) | Speedup vs. Fixed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Fixed fixed 512-character padding (FIFO) | 100.74 s | 114.61 ms | 8.7 /s | **79.8%** | 1.00× |
| Dynamic Length-Bucketed | 29.94 s | 34.06 ms | 29.4 /s | **7.1%** | **3.37×** |
| **TriageGate Risk + Length-Bucketed** | **30.46 s** | **34.65 ms** | **28.9 /s** | **13.5%** | **3.31×** |

Note that TriageGate Risk + Length bucketing adds only **0.59 ms/prompt** of padding overhead relative to pure length bucketing (since happy and sad groups are bucketed separately) while adding full risk-first priority ordering. Combined with Layer 0's **0.26 ms/prompt**, end-to-end latency remains **3.28× faster** than the fixed-512 baseline.

---

### 4.4 Claim 3 — Priority Queue Simulation Under Attack Floods (`util = 0.92`, `N = 2,000`)

![Benign p50 and p95 Wait Time Across Traffic Mixes](results/figures/fig2_queue_flood_latency.svg)

| Attack Mix | Policy | Benign p50 | Benign p95 | Benign Max | Attack p50 | Attack p95 | Overall Mean |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **10% attack** | FIFO | 214.55 ms | 758.89 ms | 1041.92 ms | 221.73 ms | 706.17 ms | 269.06 ms |
| **10% attack** | **Ascending Risk** | **20.89 ms** | **233.87 ms** | 1188.50 ms | 242.95 ms | 5669.45 ms | 150.70 ms |
| **10% attack** | Aged (`λ = 0.002`) | 100.31 ms | 649.86 ms | 1126.61 ms | 532.28 ms | 1019.96 ms | 225.78 ms |
| **30% attack** | FIFO | 229.70 ms | 1023.06 ms | 1309.15 ms | 225.32 ms | 996.79 ms | 311.57 ms |
| **30% attack** | **Ascending Risk** | **24.10 ms** | **183.31 ms** | 925.11 ms | 130.30 ms | 2076.66 ms | 141.73 ms |
| **30% attack** | Aged (`λ = 0.002`) | 82.79 ms | 802.35 ms | 1173.76 ms | 344.67 ms | 1216.37 ms | 241.10 ms |
| **60% flood** | FIFO | 419.00 ms | 1350.39 ms | 1563.24 ms | 418.80 ms | 1301.74 ms | 462.66 ms |
| **60% flood** | **Ascending Risk** | **25.37 ms** | **151.98 ms** | **365.17 ms** | 90.83 ms | 1913.32 ms | 195.89 ms |
| **60% flood** | Aged (`λ = 0.002`) | 134.25 ms | 974.38 ms | 1255.43 ms | 490.45 ms | 1407.42 ms | 348.55 ms |

---

### 4.5 Aging Factor (`λ`) Tuning Sweep — 30% Attack Mix

![Aging Factor Trade-Off Curve](results/figures/fig3_aging_tradeoff.svg)

| `λ` (`priority = r − λ · wait_ms`) | Benign p50 | Benign p95 | Attack p95 | Takeaway |
| :---: | :---: | :---: | :---: | :--- |
| `0.0` (un-aged) | 24.10 ms | 183.31 ms | 2076.66 ms | Best median, slight tail starvation on borderline benign |
| `0.0001` | 26.87 ms | 173.40 ms | 2171.17 ms | Tail improves modestly |
| **`0.00025`** | **30.16 ms** | **167.48 ms** | **1937.97 ms** | **Sweet spot:** best Benign p95 (6.1× vs. FIFO) + tighter Attack p95 |
| `0.0005` | 33.40 ms | 182.25 ms | 1745.31 ms | Balanced anti-starvation (6.9× Benign p50 vs. FIFO) |
| `0.001` | 56.95 ms | 563.07 ms | 1397.47 ms | Strong fairness, moderate benign p95 trade-off |
| `0.002` | 82.79 ms | 802.35 ms | 1216.37 ms | Aggressive fairness |
| `0.005` | 138.08 ms | 913.87 ms | 1093.13 ms | Approaches FIFO behavior |

---

## 5. How to Reproduce

```powershell
# 1. Run full 4-claim benchmark (uses cached data/train.parquet & models/bilstm_stage1.keras)
python triagegate_benchmark.py

# 2. Regenerate aging-lambda sweep CSV and vector SVG figures
python generate_figures_and_sweep.py
```

---

## 6. Next Recommended Engineering Steps
1. **Live Async Server Prototype:** Replace the discrete-event simulator with a real `asyncio` + worker-batcher queue to measure end-to-end HTTP p50/p95 under concurrent load.
2. **Adaptive Evasion Evaluation:** Test benign-padding and Unicode-obfuscated attacks specifically crafted to lower Layer-0 scores—confirming 0% bypass (all still hit BiLSTM) and measuring only queue-position shift.
3. **Stage-2 Attribution Integration:** Wire flagged prompts directly into the 29-class attack classifier from [AI_prompt_injection_detection.ipynb](file:///c:/Users/Vishnu/Desktop/hpsp/AI_prompt_injection_detection.ipynb#L521-L626).
