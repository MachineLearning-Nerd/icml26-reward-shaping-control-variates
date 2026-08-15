# Branch audit

The original repository had one branch. It is renamed for the reader-facing
publication surface; no experiment branches were discarded or renamed because
none existed.

| Former branch | Clean branch | Tip before cleanup | Role and evidence boundary |
| --- | --- | --- | --- |
| `master` | `main` | `c6be0bb` | Original clean-room implementation and reproduction notes; now the reader-facing documentation, evidence, and publication branch. |

## Cleanup policy

- `main` is the only default branch.
- Branch names describe navigation and do not determine claim status.
- The old branch name and pre-cleanup tip remain here for provenance.
- The tracked `.trackio/` export was removed from the public repository surface;
  its historical logbook URL is recorded in `SOURCE_MANIFEST.md`.
- All reachable published commits use
  `MachineLearning-Nerd <MachineLearning-Nerd@users.noreply.github.com>` as
  both author and committer.
