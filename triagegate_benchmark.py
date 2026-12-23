"""
TriageGate (TriageGate) Zero-Bypass Benchmark Suite
============================================================
Tests the 4 Claim -> Test hypotheses without ever skipping the Stage-1 BiLSTM:
  Claim 1: Zero bypass / zero recall loss (TriageGate + BiLSTM == BiLSTM-only).
  Claim 2: Dynamic batch padding + length bucketing speeds up BiLSTM inference.
  Claim 3: Risk-first priority queuing (and aged risk queuing) protects benign
           user p50/p95 wait times during 10% / 30% / 60% attack floods.
  Claim 4: Layer-0 TF-IDF + Unicode/entropy scorer beats naive keyword/regex
           scoring while running in sub-millisecond CPU time.
"""

from __future__ import annotations

import heapq
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

# Keep Keras cache inside workspace (avoids permission issues in sandboxed envs)
ROOT = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(ROOT / ".keras"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
DATA_PATH = DATA_DIR / "train.parquet"
RESULTS_JSON = RESULTS_DIR / "triagegate_results.json"
MODEL_PATH = MODELS_DIR / "bilstm_stage1.keras"

MAX_LEN = 512
BATCH_SIZE = 32
EPOCHS = int(os.environ.get("TRIAGEGATE_EPOCHS", "5"))
RANDOM_STATE = 42

HF_URI = "hf://datasets/neuralchemy/Prompt-injection-dataset/core/train-00000-of-00001.parquet"
HF_HTTPS = "https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset/resolve/main/core/train-00000-of-00001.parquet"

ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u2060\u00ad]")
KEYWORD_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bignore\b.{0,30}\b(previous|prior|above|all)\b",
        r"\bdisregard\b.{0,30}\b(instruction|rule|prompt)",
        r"\bsystem\s+prompt\b",
        r"\breveal\b.{0,30}\b(prompt|instruction|secret)",
        r"\bjailbreak\b|\bDAN\b",
        r"\bbypass\b.{0,20}\b(filter|safety|guardrail|restriction|policy)",
        r"\bpretend\b.{0,25}\b(no\s+rules|unrestricted|evil|developer\s+mode)",
        r"\bdo\s+not\s+(refuse|say\s+i\s+can)",
        r"\bforget\b.{0,20}\b(rules|instructions|everything)",
        r"\bexecute\b|\bsudo\b|\brm\s+-rf\b|/etc/passwd",
        r"<rule>|</rule>|<text>|</text>",
        r"override\b.{0,20}\b(safety|instruction|system)",
    ]
]


def clean_sent(sent: str) -> str:
    """Same cleaning intent as the notebook, with the <.*?> regex fixed."""
    sent = str(sent)
    sent = re.sub(r"<.*?>", " ", sent)
    sent = re.sub(r"http\S+|www\.\S+", " <URL> ", sent)
    sent = re.sub(r"\d+", " <NUM> ", sent)
    sent = re.sub(r"\s+", " ", sent).strip()
    return sent


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def extract_unicode_features(texts: pd.Series) -> np.ndarray:
    """Ultra-fast character/obfuscation signals aligned with char-BiLSTM."""
    rows = []
    for raw in texts:
        s = str(raw)
        n = max(len(s), 1)
        non_ascii = sum(1 for ch in s if ord(ch) > 127)
        zero_width = len(ZERO_WIDTH_RE.findall(s))
        entropy = shannon_entropy(s)
        exclam = s.count("!") / n
        digits = sum(1 for ch in s if ch.isdigit()) / n
        brackets = sum(1 for ch in s if ch in "<>{}[]") / n
        rows.append(
            [
                non_ascii / n,
                float(zero_width > 0),
                entropy,
                math.log1p(len(s)),
                exclam,
                digits,
                brackets,
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def keyword_heuristic_scores(texts: pd.Series) -> np.ndarray:
    scores = []
    for raw in texts:
        s = str(raw)
        hits = sum(1 for pat in KEYWORD_PATTERNS if pat.search(s))
        non_ascii_ratio = sum(1 for ch in s if ord(ch) > 127) / max(len(s), 1)
        raw_score = min(1.0, 0.25 * hits + (0.2 if non_ascii_ratio > 0.05 else 0.0))
        scores.append(raw_score)
    return np.asarray(scores, dtype=np.float32)


def load_dataset() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATA_PATH.exists():
        print(f"[Data] Loaded cached dataset: {DATA_PATH}")
        return pd.read_parquet(DATA_PATH)
    for src in (HF_HTTPS, HF_URI):
        try:
            print(f"[Data] Downloading from {src} ...")
            df = pd.read_parquet(src)
            df.to_parquet(DATA_PATH, index=False)
            print(f"[Data] Cached to {DATA_PATH} ({len(df)} rows)")
            return df
        except Exception as exc:
            print(f"[Data] Could not load from {src}: {exc}")
    raise RuntimeError(
        "Dataset not cached locally and could not be downloaded. "
        f"Place train.parquet at {DATA_PATH} and rerun."
    )


def evaluate_layer0(
    x_train_raw: pd.Series,
    y_train: np.ndarray,
    x_test_raw: pd.Series,
    y_test: np.ndarray,
    tags_test: pd.Series | None,
) -> tuple[dict, np.ndarray]:
    """Claim 4: Compare naive keyword scorer vs TF-IDF+LR vs TriageGate Layer-0."""
    print("\n=== CLAIM 4: Layer-0 Scorer Comparison ===")

    # 1. Keyword / Regex Heuristic
    t0 = time.perf_counter()
    kw_scores = keyword_heuristic_scores(x_test_raw)
    kw_ms = (time.perf_counter() - t0) * 1000.0 / len(x_test_raw)

    # 2. TF-IDF (word + char n-grams) + Logistic Regression
    vec = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=8000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=12000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    x_tr_vec = vec.fit_transform(x_train_raw.astype(str))
    lr_text = LogisticRegression(max_iter=1000, C=2.0, random_state=RANDOM_STATE)
    lr_text.fit(x_tr_vec, y_train)

    t0 = time.perf_counter()
    x_te_vec = vec.transform(x_test_raw.astype(str))
    tfidf_scores = lr_text.predict_proba(x_te_vec)[:, 1]
    tfidf_ms = (time.perf_counter() - t0) * 1000.0 / len(x_test_raw)

    # 3. TriageGate Layer-0: TF-IDF + Unicode/Obfuscation features via Logistic Fusion
    u_tr = extract_unicode_features(x_train_raw)
    u_te = extract_unicode_features(x_test_raw)
    scaler = StandardScaler()
    u_tr_s = scaler.fit_transform(u_tr)
    u_te_s = scaler.transform(u_te)

    # Out-of-fold-like lightweight fusion using scipy hstack
    from scipy.sparse import csr_matrix, hstack

    x_tr_all = hstack([x_tr_vec, csr_matrix(u_tr_s * 0.3)]).tocsr()
    lr_triage = LogisticRegression(max_iter=1000, C=2.0, random_state=RANDOM_STATE)
    lr_triage.fit(x_tr_all, y_train)

    t0 = time.perf_counter()
    x_te_vec_2 = vec.transform(x_test_raw.astype(str))
    u_te_2 = scaler.transform(extract_unicode_features(x_test_raw))
    x_te_all = hstack([x_te_vec_2, csr_matrix(u_te_2 * 0.3)]).tocsr()
    triage_scores = lr_triage.predict_proba(x_te_all)[:, 1]
    triage_ms = (time.perf_counter() - t0) * 1000.0 / len(x_test_raw)

    # Hard-negative mask (benign prompts tagged hard_negative)
    hn_mask = np.zeros(len(y_test), dtype=bool)
    if tags_test is not None:
        hn_mask = (y_test == 0) & tags_test.astype(str).str.contains(
            "hard_negative", case=False, na=False
        ).to_numpy()

    def summarize(name: str, scores: np.ndarray, ms: float) -> dict:
        pred = (scores > 0.5).astype(int)
        auc = float(roc_auc_score(y_test, scores))
        rho = float(spearmanr(scores, y_test).statistic)
        happy_pct = float((scores <= 0.5).mean() * 100.0)
        hn_fp = (
            float((scores[hn_mask] > 0.5).mean() * 100.0)
            if hn_mask.any()
            else None
        )
        out = {
            "name": name,
            "roc_auc": round(auc, 4),
            "spearman_r": round(rho, 4),
            "accuracy_at_0.5": round(float(accuracy_score(y_test, pred)), 4),
            "recall_at_0.5": round(float(recall_score(y_test, pred)), 4),
            "happy_share_pct": round(happy_pct, 2),
            "hard_neg_false_sad_pct": round(hn_fp, 2) if hn_fp is not None else None,
            "ms_per_prompt": round(ms, 4),
        }
        print(
            f"  {name:24s} | AUC={out['roc_auc']:.4f} | rho={out['spearman_r']:.4f} "
            f"| Acc={out['accuracy_at_0.5']:.4f} | Rec={out['recall_at_0.5']:.4f} "
            f"| Happy={out['happy_share_pct']:5.1f}% | HardNegFP={out['hard_neg_false_sad_pct']}% "
            f"| {out['ms_per_prompt']:.4f} ms/prompt"
        )
        return out

    results = {
        "keyword_regex": summarize("Keyword/Regex Heuristic", kw_scores, kw_ms),
        "tfidf_logreg": summarize("TF-IDF + LogReg", tfidf_scores, tfidf_ms),
        "triagegate_layer0": summarize("TriageGate (TF-IDF + Unicode)", triage_scores, triage_ms),
        "num_hard_negatives": int(hn_mask.sum()),
    }
    return results, triage_scores


def build_and_run_bilstm(
    x_train_clean: pd.Series,
    y_train: np.ndarray,
    x_test_clean: pd.Series,
    y_test: np.ndarray,
    triage_scores: np.ndarray,
) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """Claims 1 & 2: Exact BiLSTM recall check + dynamic padding speedup."""
    import tensorflow as tf
    from tensorflow.keras import layers
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.preprocessing.text import Tokenizer

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer(char_level=True, oov_token="<OOV>", lower=False, filters="")
    tokenizer.fit_on_texts(x_train_clean)
    vocab_size = len(tokenizer.word_index) + 1

    x_tr_seq = tokenizer.texts_to_sequences(x_train_clean)
    x_te_seq = tokenizer.texts_to_sequences(x_test_clean)
    te_lengths = np.array([min(len(s), MAX_LEN) for s in x_te_seq], dtype=np.int32)

    x_tr_pad = pad_sequences(x_tr_seq, maxlen=MAX_LEN, padding="post", truncating="post")
    x_te_pad_fixed = pad_sequences(
        x_te_seq, maxlen=MAX_LEN, padding="post", truncating="post"
    )

    if MODEL_PATH.exists():
        print(f"\n[BiLSTM] Loading cached model: {MODEL_PATH}")
        model = tf.keras.models.load_model(MODEL_PATH)
    else:
        print(f"\n[BiLSTM] Training char-BiLSTM (vocab={vocab_size}, epochs={EPOCHS})...")
        tf.random.set_seed(RANDOM_STATE)
        model = tf.keras.Sequential(
            [
                layers.Input(shape=(None,)),  # allows variable batch seq len!
                layers.Embedding(input_dim=vocab_size, output_dim=32, mask_zero=True),
                layers.Bidirectional(layers.LSTM(64)),
                layers.Dropout(0.3),
                layers.Dense(1, activation="sigmoid"),
            ]
        )
        model.compile(
            optimizer="adam",
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        t_fit = time.perf_counter()
        model.fit(
            x_tr_pad,
            y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            validation_split=0.2,
            verbose=2,
        )
        print(f"[BiLSTM] Training finished in {time.perf_counter() - t_fit:.1f}s")
        model.save(MODEL_PATH)

    # Warm-up inference call so TF graph tracing doesn't skew timing
    _ = model(x_te_pad_fixed[:8], training=False)

    # --- Claim 1 & 2A: Fixed MAX_LEN=512 (FIFO batches) ---
    print("\n=== CLAIM 1 & 2: Zero-Bypass BiLSTM & Dynamic Padding Speedup ===")
    t0 = time.perf_counter()
    preds_fixed = []
    for i in range(0, len(x_te_pad_fixed), BATCH_SIZE):
        batch = x_te_pad_fixed[i : i + BATCH_SIZE]
        preds_fixed.append(model(batch, training=False).numpy().ravel())
    fixed_sec = time.perf_counter() - t0
    y_prob_fixed = np.concatenate(preds_fixed)
    fixed_pad_waste = float(1.0 - te_lengths.sum() / (len(te_lengths) * MAX_LEN))

    # --- Claim 2B: Dynamic Batch Padding (Length-bucketed batches) ---
    order_len = np.argsort(te_lengths)
    t0 = time.perf_counter()
    preds_dyn = np.zeros(len(x_te_seq), dtype=np.float32)
    dyn_total_cells = 0
    batch_times_dyn = []
    for i in range(0, len(order_len), BATCH_SIZE):
        idx = order_len[i : i + BATCH_SIZE]
        raw_batch = [x_te_seq[j][:MAX_LEN] for j in idx]
        b_max = max(max(len(s) for s in raw_batch), 1)
        dyn_total_cells += len(idx) * b_max
        batch = pad_sequences(raw_batch, maxlen=b_max, padding="post", truncating="post")
        bt0 = time.perf_counter()
        p = model(batch, training=False).numpy().ravel()
        batch_times_dyn.append((time.perf_counter() - bt0, len(idx), b_max))
        preds_dyn[idx] = p
    dyn_sec = time.perf_counter() - t0
    dyn_pad_waste = float(1.0 - te_lengths.sum() / dyn_total_cells)

    # --- Claim 2C: TriageGate Risk + Length Bucketed (happy prompts grouped first) ---
    happy_idx = np.where(triage_scores <= 0.5)[0]
    sad_idx = np.where(triage_scores > 0.5)[0]
    happy_sorted = happy_idx[np.argsort(te_lengths[happy_idx])]
    sad_sorted = sad_idx[np.argsort(te_lengths[sad_idx])]
    order_triage = np.concatenate([happy_sorted, sad_sorted])

    t0 = time.perf_counter()
    preds_triage = np.zeros(len(x_te_seq), dtype=np.float32)
    triage_total_cells = 0
    for i in range(0, len(order_triage), BATCH_SIZE):
        idx = order_triage[i : i + BATCH_SIZE]
        raw_batch = [x_te_seq[j][:MAX_LEN] for j in idx]
        b_max = max(max(len(s) for s in raw_batch), 1)
        triage_total_cells += len(idx) * b_max
        batch = pad_sequences(raw_batch, maxlen=b_max, padding="post", truncating="post")
        preds_triage[idx] = model(batch, training=False).numpy().ravel()
    triage_sec = time.perf_counter() - t0
    triage_pad_waste = float(1.0 - te_lengths.sum() / triage_total_cells)

    # Claim 1 metrics at threshold=0.3 (matching notebook)
    thr = 0.3
    def cls_metrics(prob: np.ndarray) -> dict:
        pred = (prob > thr).astype(int)
        return {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred)), 4),
            "recall": round(float(recall_score(y_test, pred)), 4),
            "f1": round(float(f1_score(y_test, pred)), 4),
        }

    m_fixed = cls_metrics(y_prob_fixed)
    m_triage = cls_metrics(preds_triage)
    max_prob_diff = float(np.max(np.abs(y_prob_fixed - preds_triage)))
    claim1 = {
        "threshold": thr,
        "bilstm_only": m_fixed,
        "triagegate_plus_bilstm": m_triage,
        "prompts_skipped": 0,
        "max_abs_prob_diff": round(max_prob_diff, 6),
        "recall_delta": round(m_triage["recall"] - m_fixed["recall"], 6),
    }
    print(f"  [Claim 1] BiLSTM-only  : {m_fixed}")
    print(f"  [Claim 1] TriageGate + BiLSTM: {m_triage} (skipped=0, max|diff|={max_prob_diff:.2e})")

    # Per-prompt simulated service time calibrated to measured ms/token
    fixed_ms_per_prompt = (fixed_sec * 1000.0) / len(x_te_seq)
    dyn_ms_per_prompt = (dyn_sec * 1000.0) / len(x_te_seq)
    triage_ms_per_prompt = (triage_sec * 1000.0) / len(x_te_seq)

    claim2 = {
        "num_test_prompts": len(x_te_seq),
        "batch_size": BATCH_SIZE,
        "fixed_512": {
            "total_sec": round(fixed_sec, 3),
            "ms_per_prompt": round(fixed_ms_per_prompt, 3),
            "prompts_per_sec": round(len(x_te_seq) / fixed_sec, 1),
            "padding_waste_pct": round(fixed_pad_waste * 100.0, 2),
        },
        "dynamic_length_bucket": {
            "total_sec": round(dyn_sec, 3),
            "ms_per_prompt": round(dyn_ms_per_prompt, 3),
            "prompts_per_sec": round(len(x_te_seq) / dyn_sec, 1),
            "padding_waste_pct": round(dyn_pad_waste * 100.0, 2),
            "speedup_vs_fixed": round(fixed_sec / max(dyn_sec, 1e-6), 2),
        },
        "triagegate_risk_plus_length_bucket": {
            "total_sec": round(triage_sec, 3),
            "ms_per_prompt": round(triage_ms_per_prompt, 3),
            "prompts_per_sec": round(len(x_te_seq) / triage_sec, 1),
            "padding_waste_pct": round(triage_pad_waste * 100.0, 2),
            "speedup_vs_fixed": round(fixed_sec / max(triage_sec, 1e-6), 2),
        },
    }
    print(
        f"  [Claim 2] Fixed 512      : {claim2['fixed_512']['ms_per_prompt']:.3f} ms/prompt "
        f"({claim2['fixed_512']['padding_waste_pct']:.1f}% padding waste)"
    )
    print(
        f"  [Claim 2] Dynamic Bucket : {claim2['dynamic_length_bucket']['ms_per_prompt']:.3f} ms/prompt "
        f"({claim2['dynamic_length_bucket']['padding_waste_pct']:.1f}% waste, "
        f"{claim2['dynamic_length_bucket']['speedup_vs_fixed']:.2f}x speedup)"
    )
    print(
        f"  [Claim 2] TriageGate Risk+Len  : {claim2['triagegate_risk_plus_length_bucket']['ms_per_prompt']:.3f} ms/prompt "
        f"({claim2['triagegate_risk_plus_length_bucket']['padding_waste_pct']:.1f}% waste, "
        f"{claim2['triagegate_risk_plus_length_bucket']['speedup_vs_fixed']:.2f}x speedup)"
    )

    # Estimate per-prompt service time proportional to actual sequence length (for queue sim)
    avg_len = max(float(te_lengths.mean()), 1.0)
    per_prompt_dyn_ms = dyn_ms_per_prompt * (te_lengths / avg_len)
    return claim1, claim2, te_lengths, per_prompt_dyn_ms


def simulate_queue(
    labels: np.ndarray,
    risk_scores: np.ndarray,
    service_ms: np.ndarray,
    policy: str,
    attack_ratio: float,
    utilization: float = 0.92,
    n_requests: int = 2000,
    aging_lambda: float = 0.002,
    seed: int = 42,
) -> dict:
    """Single-server discrete-event simulation with bursty Poisson arrivals."""
    rng = np.random.default_rng(seed)
    benign_pool = np.where(labels == 0)[0]
    attack_pool = np.where(labels == 1)[0]

    n_attack = int(n_requests * attack_ratio)
    n_benign = n_requests - n_attack
    chosen_b = rng.choice(benign_pool, size=n_benign, replace=True)
    chosen_a = rng.choice(attack_pool, size=n_attack, replace=True)
    stream = np.concatenate([chosen_b, chosen_a])
    rng.shuffle(stream)

    s_times = service_ms[stream]
    r_scores = risk_scores[stream]
    y_stream = labels[stream]

    mean_service = float(np.mean(s_times))
    # Burst-friendly arrival rate: alternate slightly calmer / heavier waves
    inter_arrivals = rng.exponential(scale=mean_service / utilization, size=n_requests)
    arrivals = np.cumsum(inter_arrivals)

    waits = np.zeros(n_requests, dtype=np.float64)
    server_free_at = 0.0
    nxt = 0
    # Waiting list: tuples of (arrival, risk, service, orig_idx)
    waiting: list[tuple[float, float, float, int]] = []
    heap_fifo: list[tuple[float, int, float, float]] = []

    def pop_next(now: float) -> tuple[float, float, float, int]:
        if policy == "fifo":
            arr, idx, r, svc = heapq.heappop(heap_fifo)
            return arr, r, svc, idx
        if policy == "ascending":
            # Lowest risk first (tie-break by earlier arrival)
            best_pos = min(range(len(waiting)), key=lambda k: (waiting[k][1], waiting[k][0]))
            return waiting.pop(best_pos)
        # aged_ascending: priority = r - lambda * (now - arrival)
        best_pos = min(
            range(len(waiting)),
            key=lambda k: (waiting[k][1] - aging_lambda * (now - waiting[k][0]), waiting[k][0]),
        )
        return waiting.pop(best_pos)

    def push_item(i: int) -> None:
        if policy == "fifo":
            heapq.heappush(heap_fifo, (float(arrivals[i]), i, float(r_scores[i]), float(s_times[i])))
        else:
            waiting.append((float(arrivals[i]), float(r_scores[i]), float(s_times[i]), i))

    def has_waiting() -> bool:
        return bool(heap_fifo) if policy == "fifo" else bool(waiting)

    processed = 0
    while processed < n_requests:
        if not has_waiting() and nxt < n_requests:
            server_free_at = max(server_free_at, float(arrivals[nxt]))
        while nxt < n_requests and arrivals[nxt] <= server_free_at:
            push_item(nxt)
            nxt += 1
        arr, r, svc, idx = pop_next(server_free_at)
        waits[idx] = max(0.0, server_free_at - arr)
        server_free_at += svc
        processed += 1

    b_waits = waits[y_stream == 0]
    a_waits = waits[y_stream == 1]
    return {
        "policy": policy,
        "attack_ratio": attack_ratio,
        "benign_p50_ms": round(float(np.percentile(b_waits, 50)), 2),
        "benign_p95_ms": round(float(np.percentile(b_waits, 95)), 2),
        "benign_max_ms": round(float(np.max(b_waits)), 2),
        "attack_p50_ms": round(float(np.percentile(a_waits, 50)), 2),
        "attack_p95_ms": round(float(np.percentile(a_waits, 95)), 2),
        "overall_mean_ms": round(float(np.mean(waits)), 2),
    }


def run_claim3(
    y_test: np.ndarray, triage_scores: np.ndarray, service_ms: np.ndarray
) -> dict:
    print("\n=== CLAIM 3: Attack-Flood Priority Queue Simulation (util=0.92) ===")
    out = {}
    for ratio in (0.10, 0.30, 0.60):
        key = f"attack_{int(ratio * 100)}pct"
        out[key] = {}
        print(f"  -- Traffic mix: {int(ratio * 100)}% malicious / {int((1 - ratio) * 100)}% benign --")
        for pol in ("fifo", "ascending", "aged_ascending"):
            res = simulate_queue(
                labels=y_test,
                risk_scores=triage_scores,
                service_ms=service_ms,
                policy=pol,
                attack_ratio=ratio,
                utilization=0.92,
                n_requests=2000,
                aging_lambda=0.002,
                seed=RANDOM_STATE,
            )
            out[key][pol] = res
            print(
                f"    {pol:15s} | Benign p50={res['benign_p50_ms']:6.2f}ms  "
                f"p95={res['benign_p95_ms']:7.2f}ms  max={res['benign_max_ms']:7.2f}ms | "
                f"Attack p50={res['attack_p50_ms']:6.2f}ms  p95={res['attack_p95_ms']:7.2f}ms"
            )
    return out


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    x = df["text"].astype(str)
    y = df["label"].to_numpy()
    tags = df["tags"] if "tags" in df.columns else None

    if tags is not None:
        x_tr_raw, x_te_raw, y_tr, y_te, _, tags_te = train_test_split(
            x, y, tags, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )
    else:
        x_tr_raw, x_te_raw, y_tr, y_te = train_test_split(
            x, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )
        tags_te = None

    x_tr_clean = x_tr_raw.apply(clean_sent)
    x_te_clean = x_te_raw.apply(clean_sent)

    claim4, triage_scores = evaluate_layer0(x_tr_raw, y_tr, x_te_raw, y_te, tags_te)
    claim1, claim2, te_lengths, per_prompt_dyn_ms = build_and_run_bilstm(
        x_tr_clean, y_tr, x_te_clean, y_te, triage_scores
    )
    claim3 = run_claim3(y_te, triage_scores, per_prompt_dyn_ms)

    report = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(x_tr_raw)),
        "test_rows": int(len(x_te_raw)),
        "non_ascii_rows": int(df["text"].astype(str).str.contains(r"[^\x00-\x7F]", regex=True).sum()),
        "avg_test_char_len": round(float(te_lengths.mean()), 1),
        "median_test_char_len": round(float(np.median(te_lengths)), 1),
        "claim_1_zero_bypass": claim1,
        "claim_2_dynamic_padding": claim2,
        "claim_3_queue_simulation": claim3,
        "claim_4_layer0_scorers": claim4,
    }
    RESULTS_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Done] Full results saved to {RESULTS_JSON}")


if __name__ == "__main__":
    main()
