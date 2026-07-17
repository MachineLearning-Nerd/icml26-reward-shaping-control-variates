# Claim 2 — Subspace expansion

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_rc2_01", "created_at": "2026-07-17T17:52:00+00:00", "title": "Claim & method"}
-->
**Claim (verbatim):** "Combining shaping-based and Q-based control variates strictly expands
variance-reduction subspace beyond doubly robust estimators."

Verified via its operational meaning on 6 sparse-reward MDPs: the optimal **combined**
estimator (Q-CV + shaping-CV) achieves strictly lower variance than the Q-CV **alone** —
i.e. the shaping CV adds a linearly independent direction (rank 1→2).

---
<!-- trackio-cell
{"type": "code", "id": "cell_rc2_02", "created_at": "2026-07-17T17:52:10+00:00", "title": "C2 verifier", "command": ["python", "repro/src/run_rscv.py"], "exit_code": 0}
-->
````bash
$ python repro/src/run_rscv.py
````
On all 6 sparse MDPs: `rank([Q-CV])=1 → rank([Q-CV | shaping])=2`, and the combined
variance-reduction strictly exceeds Q-only (e.g. 2.5e3 → 6.2e3, 1.3e-3 → 3.7e-3). The
shaping CV is linearly independent of the value-function Q-CV under sparse rewards.

**=> C2 VERIFIED** (operational subspace-expansion: combined strictly beats Q-only). The
exact formal subspace theorem box is PDF-blocked; this is the faithful, conservative
interpretation. Evidence: `outputs/rscv_summary.json`.
