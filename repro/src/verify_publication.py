"""Verify the reader-facing publication surface without launching experiments."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FINAL_NAME = "icml26-reward-shaping-control-variates"
PAPER_ID = "potpaozpjv"
CANONICAL_AUTHOR = "MachineLearning-Nerd"
CANONICAL_EMAIL = "MachineLearning-Nerd@users.noreply.github.com"
EXPECTED_BRANCHES = {"main"}


def run_git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def load_json(relative_path: str) -> object:
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


def check(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def tracked_text_errors(errors: list[str]) -> None:
    stale_name = "icml26-repro-potpaozpjv-reward-shaping-control-variates"
    private_path = re.compile(r"(?:/Users/|/home/|[A-Za-z]:\\Users\\)")
    for relative in run_git("ls-files", "-z").split("\0"):
        if not relative or relative == "repro/src/verify_publication.py":
            continue
        file_path = ROOT / relative
        if not file_path.is_file():
            continue
        try:
            content = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        check(not private_path.search(content), f"private absolute path in {relative}", errors)
        check(stale_name not in content, f"stale repository name in {relative}", errors)


def verify() -> dict[str, object]:
    errors: list[str] = []
    required = [
        "README.md",
        "STATUS.md",
        "CLAIM_EVIDENCE.md",
        "BRANCH_AUDIT.md",
        "SOURCE_MANIFEST.md",
        "sources.json",
        "evidence/claim_summary.json",
        "outputs/rscv_summary.json",
        "repro/src/run_rscv.py",
    ]
    for relative in required:
        check((ROOT / relative).is_file(), f"missing required file: {relative}", errors)

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for phrase in (
        "Reward Shaping Control Variates for Off-Policy Evaluation Under Sparse Rewards",
        "Ritam Majumdar",
        "Finale Doshi-Velez",
        "Sonali Parbhoo",
        "Thank you",
        "C1",
        "C2",
        FINAL_NAME,
        "openreview.net/forum?id=potpaozpjv",
    ):
        check(phrase in readme, f"README missing required content: {phrase}", errors)

    sources = load_json("sources.json")
    check(isinstance(sources, dict), "sources.json is not an object", errors)
    if isinstance(sources, dict):
        paper = sources.get("paper", {})
        check(isinstance(paper, dict), "paper source record is missing", errors)
        if isinstance(paper, dict):
            check(paper.get("identifier") == f"OpenReview:{PAPER_ID}", "paper identifier changed", errors)
            check(paper.get("openreview") == f"https://openreview.net/forum?id={PAPER_ID}", "OpenReview URL changed", errors)
            check(len(paper.get("authors", [])) == 3, "paper author record is incomplete", errors)
        official = sources.get("official_source", {})
        check(isinstance(official, dict) and official.get("status") == "not_identified", "official source boundary changed", errors)

    summary = load_json("evidence/claim_summary.json")
    check(isinstance(summary, dict), "claim summary is not an object", errors)
    if isinstance(summary, dict):
        check(summary.get("repository") == FINAL_NAME, "claim summary has wrong repository name", errors)
        check(summary.get("score_claim") is False, "score claim must remain false", errors)
        check(summary.get("official_author_endorsement") is False, "author endorsement must remain false", errors)
        claims = summary.get("claims", {})
        check(isinstance(claims, dict), "claim records are missing", errors)
        if isinstance(claims, dict):
            check(claims.get("C1", {}).get("status") == "VERIFIED_SCOPED_TABULAR_EXACT", "C1 boundary changed", errors)
            check(claims.get("C2", {}).get("status") == "VERIFIED_SCOPED_OPERATIONAL_NOT_FORMAL_THEOREM", "C2 boundary changed", errors)
            check(claims.get("paper_level_empirical", {}).get("promoted") is False, "paper-level empirical claim was promoted", errors)

    campaign = load_json("outputs/rscv_summary.json")
    check(isinstance(campaign, dict), "campaign summary is not an object", errors)
    if isinstance(campaign, dict):
        unbiased = campaign.get("c1_unbiased", {})
        variance = campaign.get("c1_variance_reduction", {})
        negative = campaign.get("c1_neg_control", {})
        subspace = campaign.get("c2_subspace", {})
        check(unbiased.get("ok") is True and float(unbiased.get("max_EC", 1.0)) < 1e-12, "C1 zero-mean evidence failed", errors)
        check(variance.get("ok") is True and float(variance.get("max_two_method_err", 1.0)) < 1e-9, "C1 variance evidence failed", errors)
        check(negative.get("ok") is True and abs(float(negative.get("EC_nonpotential", 0.0))) > 1e-6, "C1 negative control failed", errors)
        check(subspace.get("ok") is True, "C2 operational evidence failed", errors)

    tracked = run_git("ls-files")
    check(not any(line == ".trackio" or line.startswith(".trackio/") for line in tracked.splitlines()), "tracked .trackio export remains", errors)
    tracked_text_errors(errors)

    local_branches = set(run_git("for-each-ref", "--format=%(refname:short)", "refs/heads").splitlines())
    remote_branches = {
        ref.removeprefix("origin/")
        for ref in run_git("for-each-ref", "--format=%(refname:short)", "refs/remotes/origin").splitlines()
        if ref not in {"origin/HEAD", "origin"} and not ref.endswith("/HEAD")
    }
    check(local_branches == EXPECTED_BRANCHES, f"local branch surface mismatch: {local_branches}", errors)
    check(remote_branches == EXPECTED_BRANCHES, f"remote branch surface mismatch: {remote_branches}", errors)
    check(run_git("branch", "--show-current") == "main", "current branch is not main", errors)
    check(FINAL_NAME in run_git("remote", "get-url", "origin"), "origin remote still uses the old repository name", errors)

    branch_audit = (ROOT / "BRANCH_AUDIT.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| `[^|]+` \| `[^|]+` \|", branch_audit, flags=re.MULTILINE)
    check(len(rows) == 1, f"branch audit has {len(rows)} data rows", errors)
    check("`main`" in branch_audit, "branch audit is missing main", errors)

    identities = run_git("log", "--all", "--format=%an%x09%ae%x09%cn%x09%ce").splitlines()
    for identity in identities:
        fields = identity.split("\t")
        check(
            len(fields) == 4
            and fields[0] == CANONICAL_AUTHOR
            and fields[1] == CANONICAL_EMAIL
            and fields[2] == CANONICAL_AUTHOR
            and fields[3] == CANONICAL_EMAIL,
            f"non-canonical commit identity: {identity}",
            errors,
        )

    return {"status": "PASS" if not errors else "FAIL", "errors": errors}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-write", action="store_true", help="do not write outputs/verification.json")
    args = parser.parse_args()
    result = verify()
    if not args.no_write:
        output = ROOT / "outputs/verification.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
