# Methods & environment

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_rm_01", "created_at": "2026-07-17T17:53:00+00:00", "title": "Setup"}
-->
**Finite-horizon tabular MDP.** States `S`, actions `A`, horizon `T`, behavior `μ`,
target `π`, transitions `P`, sparse reward `r`. Trajectories enumerated exactly.
- **PDIS return** `Y = Σ_t γᵗρ_{0:t}r_t`, `ρ_{0:t}=Π_{k≤t}π(a_k|s_k)/μ(a_k|s_k)`.
- **Reward-shaping CV** (Lemma 4.2): `C_Φ = Φ(s₀)+Σ_t γᵗρ_{0:t}[γΦ(s_{t+1})−Φ(s_t)]`, `Φ(s_T)=0`.
- Moments (E, Var, Cov) as exact probability-weighted sums over all trajectories — no MC noise.

**Environment.** Python 3.12, numpy/scipy/sympy, pytest. CPU only (4 vCPU). 4/4 tests pass.

**Scope.** Clean-room CV algebra on tabular MDPs (the theorem's natural setting). Large-scale
empirical OPE experiments are out of scope. The paper PDF is bot-blocked; the CV construction
was recovered from indexed theorem snippets.
