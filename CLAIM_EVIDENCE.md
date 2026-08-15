# Claim evidence production paths

This file separates paper claims, executable checks, and the evidence that is
actually promoted. A finite clean-room check is not silently treated as a full
paper replication.

## C1 — zero mean and guaranteed optimal variance reduction

- Producer: `repro/src/run_rscv.py::main`.
- Core implementation: `repro/src/rscv.py::shaping_cv` and
  `repro/src/rscv.py::exact_moments`.
- MDP campaign: seeds `0..7`, `nS=3`, `nA=2`, horizon `T=3`, discount
  `γ=0.9`, random transition/behavior/target policies, and sparse rewards.
- Zero-mean check: the producer computes `E_μ[C_Φ]` as a probability-weighted
  sum over every enumerated trajectory and requires absolute error below
  `1e-12`. The maximum recorded absolute error is
  `1.942890293094024e-16`.
- Variance check: it computes
  `λ*=Cov(Y,C)/Var(C)`, evaluates `Var(Y−λ*C)` directly, and compares it to
  `Var(Y)−Cov(Y,C)^2/Var(C)`. The maximum two-method error is
  `7.275957614183426e-12`; the reduction check passes on all 8 MDPs.
- Negative control: `rscv.nonpotential_cv` uses action-dependent `Ψ(s,a)`;
  the fixed seed-0 control yields `E[C] = -0.5570008296785964`, showing that
  the zero-mean property depends on the potential construction.
- Durable output: `outputs/rscv_summary.json`.
- Promoted status: `VERIFIED_SCOPED_TABULAR_EXACT`.

The code therefore verifies the control-variate algebra and its finite tabular
instantiation. It does not establish the paper's entire OPE theory or every
empirical setting.

## C2 — shaping adds a variance-reduction direction

- Producer: `repro/src/run_rscv.py::main`, specifically the local
  `value_cv` and `combined_vs_single` calculations.
- MDP campaign: seeds `0..5`, `nS=3`, `nA=2`, horizon `T=3`, discount
  `γ=0.9`, sparse-reward fraction `0.12`; the value estimate `V` is drawn
  independently from a fixed RNG seed `7`.
- Q-only route: constructs a value/Q control variate and computes its optimal
  one-dimensional covariance projection against the PDIS return.
- Combined route: builds the covariance matrix for Q-CV and shaping-CV,
  computes the two-dimensional projection, and compares it with Q-only. It
  also checks the trajectory-column rank changes from `1` to `2`.
- Promotion boundary: the producer requires a strict combined gain and rank
  increase for all 6 sparse-reward MDPs. The output stores the boolean result
  as `c2_subspace.ok`; the source code is the detailed production path.
- Limitation: this is the operational meaning of subspace expansion. The exact
  formal final-paper theorem statement was not independently recovered from
  the blocked final page, so the status is not promoted as a literal
  full-theorem proof.
- Durable output: `outputs/rscv_summary.json`.
- Promoted status: `VERIFIED_SCOPED_OPERATIONAL`.

## Paper-level empirical claims

- Producer: none in this repository.
- Status: `BLOCKED_OUT_OF_SCOPE`.
- Boundary: the clean-room code covers small finite-horizon tabular MDPs and
  does not claim to reproduce the paper's larger synthetic-chain, cancer, or
  ICU/sepsis experiments.

## Reproduction commands

```bash
python repro/src/run_rscv.py
python -m pytest -q repro/tests
```

The first command refreshes the durable summary. The second checks the four
focused regression tests. Neither command should be read as an author score or
endorsement.
