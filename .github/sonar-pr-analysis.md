# Fork-safe SonarQube Cloud pull request analysis (#1401)

Design and qualification notes. User guidance is in `docs/develop.md`.

## Design

| Part | Role |
| --- | --- |
| `workflows/codecov.yaml` (`pull_request`) | Runs contributor code without secrets; keeps `coverage.xml` and the tested base SHA as the `sonar-coverage` artifact. |
| `workflows/sonar-pr.yaml` `resolve` | Trusted. Authorises the trigger, reads earlier results, finds coverage. |
| `scan` | Read-only token. Rebuilds coverage, computes the merge, replaces Sonar settings, scans, reads the gate. Only job with `SONAR_TOKEN`; only the scanner and verdict steps see it. |
| `report` | Sets `sonar/pr-analysis` on the PR head unless superseded. No Sonar token. |
| `scripts/sonar_review_policy.py` | Pure decision table. |
| `scripts/sonar_review.py` | Controller. Standard library and `gh` only. |

Records are the commit statuses written by `github-actions[bot]`; there is no other store or service.
This follows the three-workflow pattern in SonarQube Cloud's GitHub Actions documentation, hardened.

Choices worth keeping:

- `actions/checkout` refuses fork code under `workflow_run`. The sources are fetched with plain `git`
  into a data directory, with no configuration, hooks, credentials or symlinks.
- The artifact names only a base commit, which must be on `master`. A merge commit named by the
  artifact would be unsafe: forks share the repository's object store.
- `pull_request_target` is not used. `ready_for_review` is a `CodeCov` trigger instead.

## Qualified offline

- `tests/test_sonar_review.py`, `tests/test_sonar_review_policy.py`, `tests/test_codecov_quality_gate.py`.
- Targeted mutations of the controller, policy and workflow: all detected except two redundant checks
  (the policy re-checks the exact command; `..` rejection already stops path traversal).
- The coverage rebuild keeps every file, line and hit of a real `coverage.py` report.
- The merge checkout was run against a real open fork PR.
- `actionlint`, Ruff, Sphinx build. `zizmor` flags `workflow_run` and `issue_comment` as dangerous
  triggers; both are needed here, and the mitigations are the ones above.

## Not verified (needs the workflow on the default branch and the real token)

- Delivery of the three events, and the workflow approval step for first-time contributors.
- The collaborator permission lookup with the workflow's `GITHUB_TOKEN`. If it is refused, maintainers
  who are not the author are ignored, and the log says why.
- Scanner behaviour with these arguments, coverage import, the gate verdict API with `SONAR_TOKEN`.
- SonarQube Cloud decoration of a fork pull request from a `workflow_run` run.
- Internal, fork and Dependabot pull requests end to end.

First live check: one internal PR, then one fork PR with a deliberate finding (gate must fail), a
`/sonar review` on a draft, and a non-collaborator's comment (must do nothing). Then remove the
"Not yet verified" note from `docs/develop.md`.

## Limitations

- Commit statuses are per commit: two open PRs with one head are not analysed.
- Sonar dependency analysis is switched off for PR scans (`sonar.sca.enabled=false`), so that no PR
  build file is resolved while the token is present. Its effect has not been observed live.
- Coverage truthfulness cannot be shown: the tested code writes the report.
- A base or settings change invalidates a result only at the next trigger.
- Pull requests tested before this change have no coverage artifact until `CodeCov` runs again.
- A pull request that changes `.github/` or `sonar-project.properties` is analysed with `master`'s copy.
- A comment that arrives in the same seconds as another request can restart, not join, its scan.
