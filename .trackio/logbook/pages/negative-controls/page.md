# Negative controls

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_rn_01", "created_at": "2026-07-17T17:54:00+00:00", "title": "Non-potential shaping"}
-->
**Non-potential shaping breaks unbiasedness.** Replacing the state-potential `Φ(s)` with an
action-dependent `Ψ(s,a)` (a non-potential shaping) destroys the telescoping: `E_μ[C_Ψ]=−0.557 ≠ 0`.
This confirms the unbiasedness requires the *potential-based* structure (state-only), not just
any shaping — a non-potential CV would be biased.

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_rn_02", "created_at": "2026-07-17T17:54:10+00:00", "title": "Two-method variance"}
-->
**Two-method variance agreement.** The optimal-λ variance `Var(Y)−Cov²/Var(C)` (closed form)
and the direct `Var(Y−λ*C)` over enumerated trajectories agree to ≤7e-12 on all 8 MDPs — an
implementation error in either would surface as disagreement.
