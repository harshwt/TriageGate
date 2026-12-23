"""Generate aging-lambda sweep data (CSV) and crisp vector SVG figures for TriageGate (zero matplotlib dep)."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(ROOT / ".keras"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler

from triagegate_benchmark import (
    MAX_LEN,
    RANDOM_STATE,
    RESULTS_DIR,
    RESULTS_JSON,
    clean_sent,
    extract_unicode_features,
    load_dataset,
    simulate_queue,
)

FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def get_test_arrays():
    df = load_dataset()
    x = df["text"].astype(str)
    y = df["label"].to_numpy()
    x_tr_raw, x_te_raw, y_tr, y_te = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    vec = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), max_features=12000, sublinear_tf=True
                ),
            ),
        ]
    )
    x_tr_vec = vec.fit_transform(x_tr_raw)
    x_te_vec = vec.transform(x_te_raw)
    scaler = StandardScaler()
    u_tr = scaler.fit_transform(extract_unicode_features(x_tr_raw))
    u_te = scaler.transform(extract_unicode_features(x_te_raw))
    x_tr_all = hstack([x_tr_vec, csr_matrix(u_tr * 0.3)]).tocsr()
    x_te_all = hstack([x_te_vec, csr_matrix(u_te * 0.3)]).tocsr()
    lr = LogisticRegression(max_iter=1000, C=2.0, random_state=RANDOM_STATE)
    lr.fit(x_tr_all, y_tr)
    triage_scores = lr.predict_proba(x_te_all)[:, 1]

    te_lengths = np.array(
        [min(len(clean_sent(s)), MAX_LEN) for s in x_te_raw], dtype=np.int32
    )
    results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    dyn_ms = results["claim_2_dynamic_padding"]["dynamic_length_bucket"]["ms_per_prompt"]
    service_ms = dyn_ms * (te_lengths / max(float(te_lengths.mean()), 1.0))
    return results, y_te, triage_scores, service_ms


def svg_bar_panel(
    title: str,
    ylabel: str,
    labels: list[str],
    values: list[float],
    colors: list[str],
    unit: str,
    vmax: float,
    x0: float,
    y0: float,
    pw: float,
    ph: float,
) -> list[str]:
    els = [
        f'<text x="{x0 + pw/2:.1f}" y="{y0 - 12:.1f}" text-anchor="middle" '
        f'font-size="13" font-weight="700" fill="#0f172a">{title}</text>',
        f'<text x="{x0 - 38:.1f}" y="{y0 + ph/2:.1f}" text-anchor="middle" '
        f'font-size="11" fill="#334155" transform="rotate(-90 {x0 - 38:.1f} {y0 + ph/2:.1f})">{ylabel}</text>',
    ]
    for i in range(5):
        frac = i / 4.0
        yy = y0 + ph - frac * ph
        els.append(
            f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0 + pw:.1f}" y2="{yy:.1f}" '
            f'stroke="#cbd5e1" stroke-dasharray="3,3" stroke-width="1"/>'
        )
        els.append(
            f'<text x="{x0 - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" '
            f'font-size="10" fill="#475569">{vmax * frac:.0f}</text>'
        )
    els.append(f'<line x1="{x0:.1f}" y1="{y0 + ph:.1f}" x2="{x0 + pw:.1f}" y2="{y0 + ph:.1f}" stroke="#334155" stroke-width="1.2"/>')
    n = len(values)
    slot = pw / n
    bw = slot * 0.56
    for idx, (lab, val, col) in enumerate(zip(labels, values, colors)):
        bh = (val / vmax) * ph
        bx = x0 + idx * slot + (slot - bw) / 2
        by = y0 + ph - bh
        els.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>')
        els.append(
            f'<text x="{bx + bw/2:.1f}" y="{by - 6:.1f}" text-anchor="middle" '
            f'font-size="10.5" font-weight="600" fill="#0f172a">{val:.1f}{unit}</text>'
        )
        for li, line in enumerate(lab.split("\n")):
            els.append(
                f'<text x="{bx + bw/2:.1f}" y="{y0 + ph + 16 + li*13:.1f}" '
                f'text-anchor="middle" font-size="10.5" fill="#334155">{line}</text>'
            )
    return els


def make_fig1_padding(results: dict) -> None:
    c2 = results["claim_2_dynamic_padding"]
    labels = ["Fixed\nMAX_LEN=512", "Dynamic\nLength Bucket", "TriageGate\nRisk + Length"]
    ms_vals = [
        c2["fixed_512"]["ms_per_prompt"],
        c2["dynamic_length_bucket"]["ms_per_prompt"],
        c2["triagegate_risk_plus_length_bucket"]["ms_per_prompt"],
    ]
    waste_vals = [
        c2["fixed_512"]["padding_waste_pct"],
        c2["dynamic_length_bucket"]["padding_waste_pct"],
        c2["triagegate_risk_plus_length_bucket"]["padding_waste_pct"],
    ]
    colors = ["#64748b", "#0ea5e9", "#10b981"]
    body = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="820" height="310" viewBox="0 0 820 310" font-family="Segoe UI, Arial, sans-serif">',
        '<rect width="820" height="310" fill="#ffffff"/>',
    ]
    body += svg_bar_panel("BiLSTM Inference Time (Zero Skips)", "ms / prompt", labels, ms_vals, colors, " ms", 140.0, 75, 48, 300, 200)
    body += svg_bar_panel("Wasted Zero-Padding Ratio", "Padding Waste (%)", labels, waste_vals, colors, "%", 100.0, 470, 48, 300, 200)
    body.append("</svg>")
    (FIG_DIR / "fig1_padding_speedup.svg").write_text("\n".join(body), encoding="utf-8")


def make_fig2_queue(results: dict) -> None:
    c3 = results["claim_3_queue_simulation"]
    mixes = [("attack_10pct", "10% Attack"), ("attack_30pct", "30% Attack"), ("attack_60pct", "60% Flood")]
    pols = [("fifo", "FIFO", "#64748b"), ("ascending", "Ascending Risk", "#10b981"), ("aged_ascending", "Aged (0.002)", "#f59e0b")]

    def grouped(title: str, metric: str, vmax: float, x0: float) -> list[str]:
        y0, pw, ph = 52.0, 320.0, 195.0
        els = [
            f'<text x="{x0 + pw/2:.1f}" y="{y0 - 14:.1f}" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">{title}</text>',
            f'<text x="{x0 - 40:.1f}" y="{y0 + ph/2:.1f}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90 {x0 - 40:.1f} {y0 + ph/2:.1f})">Wait Time (ms)</text>',
        ]
        for i in range(5):
            frac = i / 4.0
            yy = y0 + ph - frac * ph
            els.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0+pw:.1f}" y2="{yy:.1f}" stroke="#cbd5e1" stroke-dasharray="3,3"/>')
            els.append(f'<text x="{x0-8:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#475569">{vmax*frac:.0f}</text>')
        els.append(f'<line x1="{x0:.1f}" y1="{y0+ph:.1f}" x2="{x0+pw:.1f}" y2="{y0+ph:.1f}" stroke="#334155" stroke-width="1.2"/>')
        gslot = pw / len(mixes)
        bw = (gslot * 0.72) / len(pols)
        for mi, (mkey, mlabel) in enumerate(mixes):
            gx = x0 + mi * gslot + gslot * 0.14
            for pi, (pkey, _, col) in enumerate(pols):
                v = c3[mkey][pkey][metric]
                bh = (v / vmax) * ph
                bx = gx + pi * bw
                by = y0 + ph - bh
                els.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw - 3:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
                els.append(f'<text x="{bx + (bw-3)/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="8.5" fill="#0f172a">{v:.0f}</text>')
            els.append(f'<text x="{x0 + mi*gslot + gslot/2:.1f}" y="{y0+ph+18:.1f}" text-anchor="middle" font-size="10.5" fill="#334155">{mlabel}</text>')
        return els

    body = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="840" height="320" viewBox="0 0 840 320" font-family="Segoe UI, Arial, sans-serif">',
        '<rect width="840" height="320" fill="#ffffff"/>',
    ]
    body += grouped("Benign Median Wait Time (p50)", "benign_p50_ms", 500.0, 75)
    body += grouped("Benign Tail Wait Time (p95)", "benign_p95_ms", 1600.0, 480)
    # Legend
    lx = 260
    for _, ptitle, col in pols:
        body.append(f'<rect x="{lx}" y="286" width="12" height="12" rx="2" fill="{col}"/>')
        body.append(f'<text x="{lx + 18}" y="296" font-size="11" fill="#334155">{ptitle}</text>')
        lx += 118
    body.append("</svg>")
    (FIG_DIR / "fig2_queue_flood_latency.svg").write_text("\n".join(body), encoding="utf-8")


def run_aging_sweep(y_te: np.ndarray, triage_scores: np.ndarray, service_ms: np.ndarray) -> list[dict]:
    lambdas = [0.0, 0.0001, 0.00025, 0.0005, 0.001, 0.002, 0.005]
    rows = []
    for lam in lambdas:
        res = simulate_queue(
            labels=y_te,
            risk_scores=triage_scores,
            service_ms=service_ms,
            policy="ascending" if lam == 0.0 else "aged_ascending",
            attack_ratio=0.30,
            utilization=0.92,
            n_requests=2000,
            aging_lambda=lam,
            seed=RANDOM_STATE,
        )
        res["aging_lambda"] = lam
        rows.append(res)

    df_s = pd.DataFrame(rows)
    df_s.to_csv(RESULTS_DIR / "aging_sweep_30pct.csv", index=False)

    # Pure SVG line chart
    x0, y0, pw, ph, vmax = 75.0, 50.0, 620.0, 210.0, 2400.0
    body = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="740" height="325" viewBox="0 0 740 325" font-family="Segoe UI, Arial, sans-serif">',
        '<rect width="740" height="325" fill="#ffffff"/>',
        f'<text x="{x0 + pw/2:.1f}" y="28" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">Aging Factor (lambda) Trade-Off — 30% Attack Mix (util = 0.92)</text>',
        f'<text x="24" y="{y0+ph/2:.1f}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90 24 {y0+ph/2:.1f})">Wait Time (ms)</text>',
    ]
    for i in range(5):
        frac = i / 4.0
        yy = y0 + ph - frac * ph
        body.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0+pw:.1f}" y2="{yy:.1f}" stroke="#cbd5e1" stroke-dasharray="3,3"/>')
        body.append(f'<text x="{x0-8:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#475569">{vmax*frac:.0f}</text>')
    xs = [x0 + i * (pw / (len(lambdas) - 1)) for i in range(len(lambdas))]
    for xp, lam in zip(xs, lambdas):
        body.append(f'<text x="{xp:.1f}" y="{y0+ph+18:.1f}" text-anchor="middle" font-size="10" fill="#334155">{lam:g}</text>')
    body.append(f'<text x="{x0+pw/2:.1f}" y="{y0+ph+38:.1f}" text-anchor="middle" font-size="11" fill="#334155">Aging Factor lambda (priority = r - lambda * wait_ms)</text>')

    series = [
        ("benign_p50_ms", "Benign p50", "#10b981"),
        ("benign_p95_ms", "Benign p95", "#0ea5e9"),
        ("attack_p95_ms", "Attack p95", "#ef4444"),
    ]
    for key, label, col in series:
        pts = [f"{xp:.1f},{y0 + ph - (min(float(r[key]), vmax) / vmax) * ph:.1f}" for xp, r in zip(xs, rows)]
        body.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.5" points="{" ".join(pts)}"/>')
        for pt in pts:
            cx, cy = pt.split(",")
            body.append(f'<circle cx="{cx}" cy="{cy}" r="3.5" fill="{col}"/>')

    lx = 225
    for _, label, col in series:
        body.append(f'<line x1="{lx}" y1="306" x2="{lx+18}" y2="306" stroke="{col}" stroke-width="2.5"/>')
        body.append(f'<text x="{lx+24}" y="310" font-size="11" fill="#334155">{label}</text>')
        lx += 110
    body.append("</svg>")
    (FIG_DIR / "fig3_aging_tradeoff.svg").write_text("\n".join(body), encoding="utf-8")
    return rows


def main() -> None:
    results, y_te, triage_scores, service_ms = get_test_arrays()
    make_fig1_padding(results)
    make_fig2_queue(results)
    sweep = run_aging_sweep(y_te, triage_scores, service_ms)
    print("Aging sweep (30% attack):")
    for r in sweep:
        print(
            f"  lam={r['aging_lambda']:<7g} | B_p50={r['benign_p50_ms']:6.2f} "
            f"| B_p95={r['benign_p95_ms']:7.2f} | A_p95={r['attack_p95_ms']:7.2f}"
        )
    print(f"Saved SVG figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
