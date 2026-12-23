# TriageGate: Zero-Bypass Priority Scheduling and Dynamic Batching for Prompt-Injection Detection

**Draft Research Paper** | December 2026  
**Keywords:** prompt injection detection, LLM guardrails, bidirectional LSTM, priority scheduling, dynamic batch padding, zero-bypass defense, adversarial traffic floods

---

## Abstract

Prompt injection attacks threaten the integrity and safety of Large Language Model (LLM) applications, yet deep sequence-based detectors incur substantial latency under bursty or adversarial traffic. Existing acceleration strategies typically adopt *early-exit cascades* that allow lightweight pre-filters to bypass heavier classifiers for low-risk inputs. While effective at reducing average compute, skip-based cascades introduce a fundamental security vulnerability: adaptive attackers can craft benign-padded or obfuscated prompts that fool the fast pre-filter and evade deep inspection entirely.

We propose **TriageGate**, a **zero-bypass, CPU-friendly scheduling framework** that places a sub-millisecond character- and Unicode-aware Layer-0 risk scorer (`r ∈ [0, 1]`) in front of a character-level Bidirectional LSTM (BiLSTM). Rather than skipping neural verification, TriageGate preserves **100% full inspection** and achieves acceleration through two orthogonal mechanisms: (1) **risk- and length-bucketed dynamic batch padding**, which removes wasted zero-padding computation, and (2) **starvation-free ascending-risk priority queuing** (`priority = r − λ · t_wait`), which prioritizes low-risk (*happy*) prompts ahead of high-risk (*sad*) prompts during malicious traffic bursts.

Evaluated on the `neuralchemy/Prompt-injection-dataset` (4,391 prompts; 804 non-ASCII obfuscated), TriageGate achieves **exact zero recall loss** (`0` prompts skipped, Recall = `0.9868`, `max|Δp| = 1.19 × 10⁻⁷`), a **3.31× CPU BiLSTM speedup** over fixed 512-character batching (reducing padding waste from **79.8%** to **13.5%**), and **6.1×–8.9× reductions in benign p95 wait time** under 30%–60% attack floods compared to FIFO scheduling. Our results demonstrate that **security-preserving scheduling** can match the practical latency goals of early-exit guardrails without introducing a bypassable weak link.

---

## 1. Introduction

Large Language Models (LLMs) deployed in chatbots, retrieval-augmented generation (RAG) pipelines, and tool-using agents face persistent exposure to **prompt injection** and jailbreak attacks. Character-level recurrent classifiers, such as Bidirectional LSTMs (BiLSTMs), offer a compact, GPU-free defense that handles obfuscated text, full-width Unicode, and mixed scripts more robustly than brittle keyword filters.

However, production deployment introduces a **systems bottleneck**: processing every prompt uniformly with fixed 512-character padding and first-in, first-out (FIFO) queuing wastes compute on trailing zeros and allows malicious traffic bursts to degrade latency for legitimate users. The prevailing remedy—**cascaded early-exit guardrails**—delegates low-risk prompts to fast regex or linear pre-filters that *bypass* the heavier classifier. This creates an asymmetric security weakness: any false negative at Layer 0 becomes an uninspected attack reaching the core LLM.

We ask: **Can we protect benign user latency and cut BiLSTM compute overhead *without* ever allowing Layer 0 to skip deep inspection?**

### Contributions
1. **Zero-Bypass TriageGate Architecture:** We pair a fast character/Unicode-aware Layer-0 scorer (TF-IDF word+char n-grams fused with Shannon entropy, non-ASCII ratio, and zero-width indicators) with a character-level BiLSTM where **100% of prompts** still undergo full Stage-1 verification.
2. **Dynamic Risk-and-Length Batching:** By grouping prompts by risk tier and sequence length prior to inference, TriageGate eliminates the vast majority of zero-padding operations, yielding a **3.31× speedup** on CPU without modifying model weights or skipping inputs.
3. **Adversarial-Flood Queue Evaluation:** We formulate guardrail serving as a priority queueing system under 10%, 30%, and 60% malicious traffic mixes and analyze the anti-starvation **aging parameter (`λ`)**, identifying an optimal operating point (`λ = 0.00025`) that improves *both* benign and attack tail latencies relative to un-aged priority queuing.
4. **Empirical Hard-Negative Evidence:** We show that even a Layer-0 scorer with **0.9970 ROC-AUC** misclassifies **50.0%** of benign `hard_negative` technical prompts as suspicious, empirically validating the necessity of a zero-bypass design.

---

## 2. Related Work and Threat Model

### 2.1 Cascaded Guardrails and Soft Arbitration
Modern LLM defense pipelines often chain sub-millisecond regex filters, compact transformer classifiers, and secondary LLM judges to amortize inference cost. Similarly, *soft arbiter* and *adaptive triage* patterns weigh probabilistic signals before invoking deeper inspection. Unlike skip-based cascades or heavy agent-loop LLM judges, TriageGate operates strictly at **ingress on CPU**, never delegates final allow/block authority to Layer 0, and focuses on **scheduling fairness and batching efficiency**.

### 2.2 Threat Model
We consider an adversary submitting direct or obfuscated prompt injections to an ingress guardrail protecting a downstream LLM. The adversary may:
- Embed malicious directives within non-ASCII/full-width Unicode or high-entropy payloads;
- Attempt **benign padding** to depress a lightweight Layer-0 risk score;
- Generate **adversarial request bursts** (30%–60% malicious traffic) aiming to inflate latency for legitimate users.

Under TriageGate's zero-bypass invariant, fooling Layer 0 **cannot** prevent Stage-1 BiLSTM inspection—at worst, it influences a prompt's temporary queue ordering.

---

## 3. TriageGate Architecture

TriageGate comprises three sequential stages (originally prototyped around an intuitive low-risk *"happy"* vs. suspicious *"sad"* triage metaphor):

1. **Layer-0 Fast Scorer (`r ∈ [0, 1]`):** Extracts a union of word `(1,2)` and character-boundary `(3,5)` sublinear TF-IDF features fused with seven character/obfuscation cues (non-ASCII ratio, zero-width character flag, Shannon entropy, log-length, exclamation density, digit ratio, and bracket/markup density). A calibrated Logistic Regression head emits a continuous maliciousness score `r`, tagging prompts with `r ≤ 0.5` as *happy* and `r > 0.5` as *sad*.
2. **Aged Ascending-Risk Priority Queue:** Incoming prompts wait in a priority queue ordered by:
   $$\text{priority}(x) = r(x) - \lambda \cdot t_{\text{wait}}(x)$$
   where $t_{\text{wait}}(x)$ is elapsed queue wait time (ms) and $\lambda \ge 0$ prevents starvation of borderline benign prompts falsely scored as *sad*.
3. **Length-Bucketed Stage-1 BiLSTM (and Optional Stage-2 Attribution):** Batches of size `32` are assembled from the front of each risk group, sorted by character length, and dynamically padded only to the longest prompt in that batch. Because the BiLSTM uses `mask_zero=True` with variable-length input shape `(None,)`, outputs remain numerically equivalent to fixed-512 inference. Flagged prompts may subsequently route to a 29-class Stage-2 BiLSTM for attack taxonomy logging.

```mermaid
flowchart LR
    P["Incoming Prompt"] --> L0["Layer-0 Scorer<br/>(TF-IDF + Unicode, 0.26 ms)"]
    L0 --> Q["Aged Ascending Risk Queue<br/>priority = r - lambda * wait"]
    Q --> B["Length-Bucketed Batcher<br/>(dynamic padding, size=32)"]
    B --> S1["Stage-1 Char-BiLSTM<br/>(100% of prompts checked)"]
    S1 -->|"Benign"| LLM["Core LLM"]
    S1 -->|"Flagged"| S2["Stage-2 Attack Classifier<br/>(29 categories / Block)"]
```

---

## 4. Experimental Setup

- **Dataset:** `neuralchemy/Prompt-injection-dataset` (`core/train-00000-of-00001.parquet`), containing **4,391** labeled prompts (`804` with non-ASCII characters). We apply a stratified 80/20 split (`3,512` train, `879` test, `random_state = 42`).
- **Preprocessing:** HTML/XML tags stripped via `re.sub(r'<.*?>', " ", sent)` (correcting a `<*.?>` bug in the original notebook baseline), URLs replaced with `<URL>`, digits normalized to `<NUM>`, and whitespace collapsed.
- **Stage-1 Model:** Character-level tokenizer (`lower=False`, `vocab_size=1407`), `Embedding(1407, 32, mask_zero=True)`, `Bidirectional(LSTM(64))`, `Dropout(0.3)`, and `Dense(1, sigmoid)` (`94,817` trainable parameters). Trained on CPU for 5 epochs with Adam and binary cross-entropy (`validation_split=0.2`). Classification threshold is `0.3`, matching the project baseline.
- **Queue Simulation:** Single-server discrete-event simulation with Poisson arrivals (`utilization = 0.92`, `N = 2,000` requests per run), using empirical Layer-0 risk scores and length-proportional service times calibrated to measured dynamic-batch CPU latency.
- **Hardware / Software:** Python 3.13.7, TensorFlow 2.20.0 (CPU-only execution).

---

## 5. Results and Ablation Study

### 5.1 Layer-0 Scorer Effectiveness (Claim 4)

| Scorer | ROC-AUC | Spearman ρ | Acc (@0.5) | Rec (@0.5) | Hard-Neg False "Sad" | CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Keyword / Regex | 0.6566 | 0.3894 | 0.3970 | 0.0000 | 0.0% | 0.0582 ms |
| TF-IDF + LogReg | 0.9965 | 0.8416 | 0.9625 | 0.9906 | 50.0% | 0.2237 ms |
| **TriageGate (TF-IDF + Unicode)** | **0.9970** | **0.8424** | **0.9761** | **0.9906** | **50.0%** | **0.2610 ms** |

Adding the seven lightweight Unicode/entropy features raises accuracy by **+1.36 percentage points** (`0.9625 → 0.9761`) and ROC-AUC to **0.9970** at only **0.037 ms** extra cost per prompt. Crucially, the **50.0% false-sad rate** on benign `hard_negative` prompts (e.g., DevOps prompts containing *execute* or *bypass*) underscores why Layer 0 should *prioritize*, not *reject* or *bypass*, deep inspection.

### 5.2 Zero-Bypass Guarantee & Dynamic Padding Speedup (Claims 1 & 2)

| Pipeline / Batching | Accuracy | Precision | Recall | F1 | ms / Prompt | Padding Waste | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed 512-character padding (FIFO) | 0.9613 | 0.9509 | **0.9868** | 0.9685 | 114.61 | 79.8% | 1.00× |
| Dynamic Length Bucket | 0.9613 | 0.9509 | **0.9868** | 0.9685 | 34.06 | 7.1% | **3.37×** |
| **TriageGate (Risk + Length Bucket)** | **0.9613** | **0.9509** | **0.9868** | **0.9685** | **34.65** | **13.5%** | **3.31×** |

Every single test prompt (`879/879`) passes through the BiLSTM, with maximum probability deviation `max|Δp| = 1.19 × 10⁻⁷` and **`recall_delta = 0.0000`**. Eliminating trailing zeros cuts padding waste from **79.8%** to **13.5%**, achieving a **3.31× speedup** before even accounting for priority queuing.

![Inference Time and Padding Waste](results/figures/fig1_padding_speedup.svg)

### 5.3 Benign Latency Protection Under Attack Floods (Claim 3)

| Traffic Mix | Policy | Benign p50 | Benign p95 | Attack p50 | Attack p95 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **10% attack** | FIFO | 214.55 ms | 758.89 ms | 221.73 ms | 706.17 ms |
| **10% attack** | Ascending Risk | **20.89 ms (10.3×)** | **233.87 ms (3.2×)** | 242.95 ms | 5669.45 ms |
| **10% attack** | Aged (`λ = 0.002`) | 100.31 ms | 649.86 ms | 532.28 ms | 1019.96 ms |
| **30% attack** | FIFO | 229.70 ms | 1023.06 ms | 225.32 ms | 996.79 ms |
| **30% attack** | Ascending Risk | **24.10 ms (9.5×)** | **183.31 ms (5.6×)** | 130.30 ms | 2076.66 ms |
| **30% attack** | Aged (`λ = 0.002`) | 82.79 ms | 802.35 ms | 344.67 ms | 1216.37 ms |
| **60% flood** | FIFO | 419.00 ms | 1350.39 ms | 418.80 ms | 1301.74 ms |
| **60% flood** | Ascending Risk | **25.37 ms (16.5×)** | **151.98 ms (8.9×)** | 90.83 ms | 1913.32 ms |
| **60% flood** | Aged (`λ = 0.002`) | 134.25 ms | 974.38 ms | 490.45 ms | 1407.42 ms |

![Queue Wait Time Across Attack Mixes](results/figures/fig2_queue_flood_latency.svg)

Under escalating malicious floods (10% → 30% → 60%), FIFO benign median wait nearly doubles (`214.55 ms → 419.00 ms`), whereas TriageGate ascending-risk scheduling holds benign median wait essentially flat (`20.89 ms → 25.37 ms`, **16.5× faster than FIFO** at 60% attack load).

### 5.4 Aging Parameter (`λ`) Sensitivity Analysis

![Aging Factor Trade-Off Curve](results/figures/fig3_aging_tradeoff.svg)

Sweeping `λ ∈ [0, 0.005]` at 30% attack mix reveals a notable **Pareto-optimal sweet spot** at **`λ = 0.00025`**:
- Benign p50 remains **30.16 ms** (**7.6×** faster than FIFO);
- Benign p95 drops to **167.48 ms** (**6.1×** faster than FIFO, outperforming un-aged `λ = 0` at `183.31 ms` by relieving starvation of borderline benign prompts);
- Attack p95 tightens from `2076.66 ms` to **`1937.97 ms`**.

---

## 6. Discussion and Limitations

1. **Simulated vs. Live Serving Queue:** Claim 3 uses a discrete-event single-server simulator calibrated with measured CPU timings. Real HTTP deployment introduces network jitter, asynchronous batching timeouts, and multi-worker contention.
2. **Dataset Scope & Generalization:** All experiments use a single public dataset (`4,391` rows). Cross-dataset validation (e.g., against external jailbreak and indirect injection benchmarks) is required before asserting broad generalization.
3. **Adversarial Priority Manipulation:** Although TriageGate eliminates *bypass* evasion, an attacker crafting benign-padded payloads may still shift a malicious prompt into the *happy* queue slot—degrading queue isolation during a flood (though Stage-1 inspection still catches the payload).
4. **Hard-Negative Calibration:** A `50.0%` false-sad rate on `hard_negative` benign prompts means technical users wait behind standard benign prompts more often than necessary under un-aged scheduling.

---

## 7. Future Work

- **Online Async Serving Benchmark:** Implement a live `asyncio` batching service and evaluate p50/p95/p99 HTTP latency under realistic concurrent client load.
- **Hard-Negative Distillation:** Periodically retrain Layer 0 using Stage-1 BiLSTM disagreements on benign `hard_negative` prompts to steadily reduce false-sad escalations.
- **Chunked Max-Score Defense:** Score long prompts across overlapping windows (`r = max_i r(chunk_i)`) to defend queue ordering against benign-padding dilution.
- **Cross-Dataset & Stage-2 Integration:** Evaluate on out-of-distribution prompt-injection corpora and report end-to-end latency including 29-class Stage-2 attribution.

---

## 8. Conclusion

TriageGate demonstrates that accelerating prompt-injection guardrails does **not** require sacrificing security coverage. By combining a **0.26 ms** character- and Unicode-aware Layer-0 risk scorer with **dynamic length-bucketed batching** and **aged ascending-risk priority queuing**, TriageGate preserves **100% Stage-1 BiLSTM inspection** (`0` bypassed prompts, `0.9868` recall) while delivering **3.31× CPU compute speedup** and up to **16.5× lower benign median wait time** under heavy malicious traffic floods.

---

## References

1. Neuralchemy, *Prompt Injection Dataset* (`neuralchemy/Prompt-injection-dataset`), Hugging Face Datasets.
2. S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.
3. K. Greshake et al., "Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection," *ACM AISec*, 2023.
4. OWASP Foundation, *OWASP Top 10 for Large Language Model Applications — LLM01: Prompt Injection*.
5. Project Baseline Notebook: `AI_prompt_injection_detection.ipynb` (workspace artifact).
