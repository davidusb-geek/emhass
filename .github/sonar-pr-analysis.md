# Fork pull request analysis (#1401): design notes

User guidance is in `docs/develop.md`.

`CodeCov` (unprivileged) keeps `coverage.xml` and the tested base SHA. `sonar-pr.yaml`, running from
`master`, has three jobs: `resolve` (authorise, deduplicate, answer), `scan` (read-only token; the
only job with `SONAR_TOKEN`; Sonar's scan and quality-gate actions) and `report` (status and reply).
The only stored state is the `sonar/pr-<number>` commit status written by `github-actions[bot]`.
Trusted analysis of this repository's own branches and of `master` is unchanged.

Constraints to keep:

- Never execute anything from the pull request in `sonar-pr.yaml`. `actions/checkout` refuses fork
  code under `workflow_run`; sources are fetched with plain `git` without config, hooks or symlinks.
- The artifact supplies only a base SHA, which must be on `master`. A merge commit it named could
  hold any tree, because forks share the object store.
- SonarQube Cloud documents analysis of the PR branch head. This analyses the merge of head and base,
  as the existing `CodeCov` job does, because that is what coverage was measured on.
- `pull_request_target` is not used; `sonar-pr-ready.yaml` carries the draft-to-ready event.

A failed quality-gate step still passes its verdict on: the runner (checked at actions/runner
`75697f7`) processes composite and job outputs after a failed step.

Unverified until it runs from `master`: event delivery, fork decoration, coverage import through the
rewritten `<source>` path, and Dependabot.
