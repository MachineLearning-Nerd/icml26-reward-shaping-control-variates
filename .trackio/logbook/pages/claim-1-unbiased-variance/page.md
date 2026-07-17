# Claim 1 — Unbiased + guaranteed variance reduction

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_rc1_01", "created_at": "2026-07-17T17:51:00+00:00", "title": "Claim & method"}
-->
**Claim (verbatim):** "Reward-Shaping Control Variates provide unbiased off-policy
evaluation with guaranteed variance reduction under sparse rewards."

Verified (Theorem 4.3 / Lemma 4.2), exact enumeration over 8 generic sparse-reward MDPs:
- **(i) Zero-mean CV:** `E_μ[C_Φ] == 0` (max |E|=1.8e-16). The `Φ(s₀)` prefix + `Φ(s_T)=0`
  boundary make `Σ γᵗρ_{0:t}[γΦ(s_{t+1})−Φ(s_t)]` telescope to `−Φ(s₀)` in expectation, so the
  prefix cancels it → `E[C_Φ]=0` → the shaped estimator `Y−λC_Φ` is unbiased.
- **(ii) Universal variance reduction:** optimal `λ*=Cov(Y,C)/Var(C)` gives
  `Var(Y−λ*C)=Var(Y)−Cov²/Var(C) ≤ Var(Y)` (equality iff Cov=0). Verified two ways: direct
  `Var(Y−λ*C)` over trajectories vs closed form — agree to 7e-12; reduction holds on 8/8 MDPs.

---
<!-- trackio-cell
{"type": "code", "id": "cell_rc1_02", "created_at": "2026-07-17T17:51:10+00:00", "title": "C1 verifier", "command": ["python", "repro/src/run_rscv.py"], "exit_code": 0}
-->
````bash
$ python repro/src/run_rscv.py
````
**=> C1 VERIFIED.** Unbiased (`E[C_Φ]=0`) + universal variance reduction (optimal-λ, two methods).
Negative control: a non-potential shaping breaks unbiasedness. Evidence: `outputs/rscv_summary.json`.
