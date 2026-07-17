# Repro - Reward Shaping Control Variates (potpaozpjv)

Clean-room reproduction of *Reward Shaping Control Variates for OPE Under Sparse Rewards*
(OpenReview `potpaozpjv`).

The reward-shaping control variate for the PDIS return is
`C_Φ = Φ(s₀)+Σ γᵗρ_{0:t}[γΦ(s_{t+1})−Φ(s_t)]` with boundary `Φ(s_T)=0` — the `Φ(s₀)` prefix
makes it a **zero-mean** CV.

## Claims
| Claim | Statement | Verdict |
| --- | --- | --- |
| **C1** | Unbiased OPE with guaranteed variance reduction | **VERIFIED** |
| **C2** | Shaping CV strictly expands the variance-reduction subspace | **VERIFIED** |

## Pages
- [Claim 1 — unbiased + variance reduction](claim-1-unbiased-variance) · [Claim 2 — subspace](claim-2-subspace)
- [Methods & environment](methods-environment) · [Negative controls](negative-controls) · [Conclusion](conclusion)

All exact enumeration over finite-horizon MDPs. CPU only.
