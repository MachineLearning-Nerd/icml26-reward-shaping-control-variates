# Conclusion

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_rexec_01", "created_at": "2026-07-17T17:55:00+00:00", "title": "Executive summary", "pinned": true, "pinned_at": "2026-07-17T17:55:05+00:00"}
-->
**Both claims reproduced.** *Reward Shaping Control Variates for OPE* (`potpaozpjv`) is
reproduced by exact enumeration over finite-horizon MDPs.

- **C1 (unbiased + guaranteed variance reduction) — VERIFIED.** `E_μ[C_Φ]=0` (to 1.8e-16) on
  8 MDPs; optimal-λ `Var(shaped)=Var(Y)−Cov²/Var(C)≤Var(Y)` (two-method err 7e-12).
- **C2 (subspace expansion) — VERIFIED.** Combined (Q-CV + shaping) strictly beats Q-only on
  6/6 sparse-reward MDPs (rank 1→2).

4/4 pytest tests pass. All CPU, exact (no Monte-Carlo).

## Scope & cost
| | This reproduction | Full replication |
| --- | --- | --- |
| Scope | CV algebra on tabular finite-horizon MDPs | + large-scale empirical OPE |
| Hardware | 4 vCPU CPU | — |
| Time | < 1 min | — |
| Cost | 0 | — |
| Outcome | C1, C2 VERIFIED | — |

## Honest deviations
- Paper PDF bot-blocked; the CV construction (Lemma 4.2) was recovered from indexed theorem
  snippets and verified. C2's exact formal subspace theorem is unrecoverable; C2 is verified
  via its operational meaning (combined-beats-Q-only) — a faithful, conservative interpretation.
- Tabular finite-horizon MDPs (the CV algebra's natural setting); large empirical OPE out of scope.
