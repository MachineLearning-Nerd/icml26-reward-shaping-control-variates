# Source manifest

## Paper and venue

| Purpose | Source | Audit note |
| --- | --- | --- |
| Final paper record | [OpenReview: potpaozpjv](https://openreview.net/forum?id=potpaozpjv) | The direct page required browser verification during this audit; the URL is retained as the canonical paper link. |
| Official venue listing | [ICML 2026 downloads](https://icml.cc/Downloads/2026) | The exact paper title is listed by the official ICML site. |
| Final author order | [Sonali Parbhoo's OpenReview profile](https://openreview.net/profile?id=~Sonali_Parbhoo2) | The ICML 2026 publication listing gives Ritam Majumdar, Finale Doshi-Velez, and Sonali Parbhoo. |

The paper title used by this repository is *Reward Shaping Control Variates for
Off-Policy Evaluation Under Sparse Rewards*. The final paper identifier is
`OpenReview:potpaozpjv`.

## Indexed evidence limitation

The final OpenReview page was challenge-protected at audit time. The formula
and theorem snippets used to reconstruct the clean-room control variate were
also visible in indexed OpenReview text for an earlier submission with the same
title ([indexed record](https://openreview.net/forum?id=NruZbloyFB)). That earlier
record is ancillary evidence only; it is not substituted for the final ICML
record, and this repository does not claim that its numbering is identical to
the final paper. The local implementation labels the recovered construction
as Lemma 4.2 / Theorem 4.3 because those labels are present in the original
campaign notes.

## Official implementation and data

No official author implementation, released dataset, or pinned upstream commit
was identified in the repository audit. Accordingly, there is no upstream code
claim or source pin in this repository.

## Campaign and historical provenance

- Evidence producer: `python repro/src/run_rscv.py`.
- Durable summary: `outputs/rscv_summary.json`.
- Historical logbook: [DineshAI/potpaozpjv](https://huggingface.co/spaces/DineshAI/potpaozpjv).
- The logbook is historical provenance only. It is not treated as primary paper
  evidence, and no live judge score or author endorsement is claimed.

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

## Thank-you note

Thank you to Ritam Majumdar, Finale Doshi-Velez, and Sonali Parbhoo for the
research and for making the paper available for independent study. This audit
is intended as a respectful, clean-room examination of the paper's central
control-variate mechanism. It is independent work and does not imply review,
approval, or endorsement by the authors.
