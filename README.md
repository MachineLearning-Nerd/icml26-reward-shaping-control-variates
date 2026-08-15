# ICML 2026 — Reward Shaping Control Variates for Off-Policy Evaluation Under Sparse Rewards

Independent clean-room audit of *Reward Shaping Control Variates for
Off-Policy Evaluation Under Sparse Rewards*.

Paper: [OpenReview: potpaozpjv](https://openreview.net/forum?id=potpaozpjv) ·
[ICML 2026 downloads](https://icml.cc/Downloads/2026)<br>
Authors: Ritam Majumdar, Finale Doshi-Velez, and Sonali Parbhoo<br>
Repository: `icml26-reward-shaping-control-variates` · owner:
`MachineLearning-Nerd`

## Current verdict

Overall status: **VERIFIED SCOPED — TABULAR ALGEBRA AUDIT, NOT A FULL PAPER
REPLICATION**.

| Claim | Verdict | What this repository actually establishes |
| --- | --- | --- |
| C1 — unbiased reward-shaping control variate with optimal variance reduction | `VERIFIED_SCOPED_TABULAR_EXACT` | Exact trajectory enumeration gives `max |E[C_Φ]| = 1.9429e-16` on 8 finite-horizon MDPs and agrees with the closed-form optimal-λ variance identity to `7.276e-12`; a non-potential negative control has `E[C] = -0.5570`. |
| C2 — shaping expands the variance-reduction subspace | `VERIFIED_SCOPED_OPERATIONAL` | On 6 sparse-reward MDPs, the combined Q-CV plus shaping-CV has rank `1 → 2` and strictly improves the covariance projection over Q-only. The exact formal theorem box was not independently recovered. |
| Paper-level large-scale empirical results | `BLOCKED_OUT_OF_SCOPE` | The repository does not reproduce the paper's full synthetic-chain, cancer, or ICU/sepsis empirical program. |

No score improvement, author endorsement, or claim of reproducing every paper
result is made here. The verdicts describe only the executable evidence in this
repository.

## What the paper does

The paper studies off-policy evaluation (OPE) when rewards are sparse. Its
central construction adds a potential-based reward-shaping control variate to
the per-decision importance-sampling (PDIS) return:

```text
Y     = Σₜ γᵗ ρ₀:ₜ rₜ
C_Φ   = Φ(s₀) + Σₜ γᵗ ρ₀:ₜ [γ Φ(sₜ₊₁) − Φ(sₜ)],   with Φ(s_T)=0
```

Under the stated finite-horizon assumptions, the potential terms telescope in
expectation. This gives a zero-mean control variate, so `Y − λ C_Φ` remains
unbiased; choosing the covariance-optimal `λ` cannot increase variance. The
paper also argues that combining shaping-based and value/Q-based control
variates can provide an additional variance-reduction direction under sparse
rewards.

This repository checks those mathematical mechanisms with small tabular MDPs.
It does not claim that the finite examples establish the paper's full theorem
or large-scale empirical conclusions.

## Claim-to-evidence map

The exact production paths and evidence boundaries are documented in
[CLAIM_EVIDENCE.md](CLAIM_EVIDENCE.md).

### C1 — zero mean and variance reduction

`repro/src/run_rscv.py::main` calls `random_mdp` for seeds `0..7` and
`rscv.exact_moments` to enumerate every nonzero-probability trajectory. It
checks the zero mean of `C_Φ`, compares direct variance with
`Var(Y) − Cov(Y,C)² / Var(C)`, and runs a non-potential action-dependent
negative control. The producer writes
[`outputs/rscv_summary.json`](outputs/rscv_summary.json).

### C2 — operational subspace expansion

The same producer builds a value/Q control variate and a shaping control
variate for seeds `0..5`. Its `combined_vs_single` calculation compares the
one-dimensional Q projection with the two-dimensional covariance projection
and checks rank `1 → 2`. This is an operational test of added variance
reduction, not an independent proof of an unrecovered formal theorem.

## Reproduce the current audit

Use Python 3.12 or another supported Python version in the range declared by
[`pyproject.toml`](pyproject.toml):

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install numpy scipy sympy pytest

python repro/src/run_rscv.py
python -m pytest -q repro/tests
```

The publication checks are lightweight and do not launch experiments:

```bash
python repro/src/verify_publication.py
python repro/src/publication_gate.py --skip-producers
```

## Verification method and boundaries

- `repro/src/rscv.py` implements PDIS, the potential-based control variate,
  the non-potential negative control, and exact weighted moments.
- `repro/src/run_rscv.py` enumerates finite-horizon trajectories; it uses no
  Monte Carlo sampling for the reported identities.
- `repro/tests/` contains four focused regression tests. The historical audit
  record reports 4/4 passing tests; rerun the commands above for a fresh
  environment-level check.
- The direct final OpenReview page required browser verification during this
  audit. The source boundary and indexed-evidence limitation are recorded in
  [SOURCE_MANIFEST.md](SOURCE_MANIFEST.md).
- No official author implementation or released dataset was identified in the
  repository audit. The historical [Hugging Face logbook](https://huggingface.co/spaces/DineshAI/potpaozpjv)
  is retained as provenance, not as a substitute for primary paper evidence.

## Repository layout

- `repro/src/rscv.py` — clean-room estimators and exact moment calculations.
- `repro/src/run_rscv.py` — C1/C2 evidence producer.
- `repro/tests/` — focused tests for the stated scoped checks.
- `outputs/rscv_summary.json` — producer summary consumed by the publication
  verifier.
- `evidence/claim_summary.json` — durable claim-promotion boundary.
- `STATUS.md` — current status and limitations.
- `CLAIM_EVIDENCE.md` — claim-to-code-to-output production paths.
- `BRANCH_AUDIT.md` — old-to-new branch mapping and branch roles.
- `SOURCE_MANIFEST.md` and `sources.json` — source provenance, citation, and
  author thank-you record.
- `repro/src/verify_publication.py` and `repro/src/publication_gate.py` —
  lightweight publication hygiene checks.

## Clean branch map

`main` is the reader-facing publication branch. The original repository had
only `master`; no experiment branches were retained or renamed because there
was no separate branch history to classify.

| Clean branch | Role |
| --- | --- |
| `main` | Documentation, clean-room implementation, scoped evidence, and publication checks. |

## Citation

```bibtex
@inproceedings{majumdar2026reward,
  title={Reward Shaping Control Variates for Off-Policy Evaluation Under Sparse Rewards},
  author={Majumdar, Ritam and Doshi-Velez, Finale and Parbhoo, Sonali},
  booktitle={Proceedings of the International Conference on Machine Learning},
  year={2026},
  url={https://openreview.net/forum?id=potpaozpjv}
}
```

## Thank you

Thank you to Ritam Majumdar, Finale Doshi-Velez, and Sonali Parbhoo for the
paper and for making this line of work available for independent study. The
paper motivated a useful, testable audit of how potential-based control
variates affect off-policy evaluation under sparse rewards. This repository is
an independent clean-room audit and does not represent the authors'
implementation, approval, or endorsement.

## Related files

- [Current status](STATUS.md)
- [Claim evidence production paths](CLAIM_EVIDENCE.md)
- [Branch audit](BRANCH_AUDIT.md)
- [Source manifest](SOURCE_MANIFEST.md)
