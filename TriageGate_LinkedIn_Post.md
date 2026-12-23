# TriageGate — LinkedIn Post Draft

> Copy-paste ready. Attach a PNG/screenshot of `results/figures/fig2_queue_flood_latency.svg`!

---

Everyone speeds up AI prompt-injection guardrails the same way:
Let a tiny, fast model mark "safe" prompts and **skip** the heavy security check.

I almost built that too — until I realized how easy it is for an attacker to trick a tiny filter and sneak right past it.

So I flipped the idea upside down and built **TriageGate: Zero-Bypass Priority Scheduling and Dynamic Batching for Prompt-Injection Detection**:

Every prompt gets a 0–1 risk score in **0.26 ms** on CPU.
- **Low risk** → front of the queue
- **Suspicious** → behind normal users
- **The rule:** **NO prompt ever skips my BiLSTM.** 100% still get checked.

So how did it get faster without cutting a single security corner?

1. **Dynamic batch padding** instead of stretching every short prompt to a fixed 512-character window → cut wasted zero-padding from **79.8% → 13.5%** (**3.31× faster** on CPU).
2. **Risk-first priority queuing + aging** → during a **60% malicious traffic flood**, normal users' median wait stayed flat at **25 ms** instead of **419 ms** (**16.5× faster** than FIFO).
3. **Recall loss:** **0.00%** (`0` prompts bypassed, `98.68%` recall preserved).

My favorite finding from the experiment?
Even a Layer-0 scorer with **0.9970 ROC-AUC** still falsely flagged **50%** of benign developer/DevOps prompts (like *"execute the deployment script"*).

That proved the whole thesis: **use fast models to schedule security, not to skip it.**

Full write-up + reproducible benchmark + figures coming in the comments. Would love honest feedback from folks working on LLM security & ML systems! 👇

#AISecurity #LLM #MachineLearning #PromptInjection #MLOps #DeepLearning #Research
