# Reproduction status

Overall status: **VERIFIED SCOPED — TABULAR ALGEBRA AUDIT, NOT A FULL PAPER
REPLICATION**.

| Claim | Status | How the result is produced |
| --- | --- | --- |
| C1 — zero-mean shaping CV and optimal variance reduction | `VERIFIED_SCOPED_TABULAR_EXACT` | `repro/src/run_rscv.py` enumerates all trajectories for 8 random finite-horizon MDPs, computes exact weighted moments, and compares direct and closed-form optimal-λ variance. |
| C1 negative control | `VERIFIED` | The same producer replaces the state potential with an action-dependent `Ψ(s,a)` and confirms a nonzero mean (`-0.5570` on the fixed seed-0 control). |
| C2 — added variance-reduction direction | `VERIFIED_SCOPED_OPERATIONAL` | For 6 sparse-reward MDPs, `combined_vs_single` compares Q-only and Q-plus-shaping covariance projections and checks rank `1 → 2`. |
| Paper-level empirical program | `BLOCKED_OUT_OF_SCOPE` | The full large-scale empirical experiments described by the paper are not included in this clean-room repository. |

## Evidence boundary

The producer currently records the headline checks in
[`outputs/rscv_summary.json`](outputs/rscv_summary.json). C1's reported
thresholds are `|E[C_Φ]| < 1e-12` and direct-versus-closed variance error
`< 1e-9`. C2 is intentionally labeled operational: the exact final-paper
formal subspace theorem could not be independently retrieved, so the repository
does not promote this finite test to a literal full-theorem reproduction.

All calculations are CPU-only exact enumeration over small tabular MDPs. They
are evidence for the stated scope, not a score, author endorsement, or claim
that every paper result has been reproduced.

## Lightweight publication gate

```bash
python repro/src/verify_publication.py
python repro/src/publication_gate.py --skip-producers
```

These checks validate the documentation, source manifest, claim boundary,
branch surface, commit attribution, and tracked-file hygiene without launching
the scientific producer.
