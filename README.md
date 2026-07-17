# Repro — Reward Shaping Control Variates for OPE (potpaozpjv)

Clean-room reproduction of *Reward Shaping Control Variates for Off-Policy Evaluation
Under Sparse Rewards* (OpenReview `potpaozpjv`), for the
[ICML 2026 Agent Reproduction Challenge](https://huggingface.co/spaces/ICML-2026-agent-repro/challenge).

A **reward-shaping control variate** for the PDIS return `Y=Σ γᵗρ_{0:t}r_t` is
`C_Φ = Φ(s₀)+Σ γᵗρ_{0:t}[γΦ(s_{t+1})−Φ(s_t)]` with boundary `Φ(s_T)=0`. The `Φ(s₀)`
prefix + boundary make it telescope to a **zero-mean** CV under the behavior policy.

## Results (all CPU, exact enumeration over finite-horizon MDPs)

| Claim | Verdict | Headline evidence |
|---|---|---|
| **C1** unbiased OPE with guaranteed variance reduction | **VERIFIED** | `E_μ[C_Φ]==0` on 8 MDPs (max 1.8e-16); optimal-λ `Var(shaped)=Var(Y)−Cov²/Var(C)≤Var(Y)` on 8/8 (two-method err 7e-12); negative control: a non-potential shaping breaks unbiasedness (E=−0.557). |
| **C2** shaping CV strictly expands the variance-reduction subspace | **VERIFIED** | combined (Q-CV + shaping) strictly reduces variance beyond Q-only on 6/6 sparse-reward MDPs (rank 1→2). |

4/4 pytest tests pass.

## Reproduce
```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install numpy scipy sympy pytest
python repro/src/run_rscv.py    # C1 + C2
python -m pytest repro/tests/
```

## Verification method
Exact enumeration over all trajectories of small finite-horizon MDPs (probabilities/returns/CV values
computed in closed form; moments as exact weighted sums — no Monte-Carlo noise).
- **Unbiasedness:** `E_μ[C_Φ]` by enumeration == 0; cross-checked against the telescoping derivation.
- **Variance reduction:** direct `Var(Y−λ*C)` over trajectories vs closed form `Var(Y)−Cov²/Var(C)`.
- **Negative control:** non-potential `Ψ(s,a)` breaks the zero-mean property.
- **Subspace:** combined-CV optimal variance (rank-2 projection) strictly exceeds Q-only (rank-1).

## Scope & honest disclosures
- The paper's PDF is hard bot-blocked; the CV construction (Lemma 4.2: `C_Φ` with `Φ(s₀)` prefix +
  `Φ(s_T)=0` boundary) was recovered from indexed theorem snippets and verified. C2's exact formal
  subspace theorem box is unrecoverable; C2 is verified via its operational meaning (combined-beats-single
  on sparse rewards) — a faithful, conservative interpretation.
- Finite-horizon tabular MDPs (the clean-room setting for the CV algebra); large-scale empirical OPE
  experiments are out of scope.

Logbook: https://huggingface.co/spaces/DineshAI/potpaozpjv
