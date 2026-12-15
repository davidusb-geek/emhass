# Fork pull request analysis (#1401): design notes

User guidance is in `docs/develop.md`.

`CodeCov` (unprivileged) keeps `coverage.xml`. `sonar-pr.yaml`, running from
`master`, has three jobs: `resolve` (authorise, deduplicate, answer), `scan` (read-only `GITHUB_TOKEN`; the
only job with `SONAR_TOKEN`, which the scanner holds while parsing untrusted files, so scope it narrowly; Sonar's scan and quality-gate actions) and `report` (status and reply).
The only stored state is the `sonar/pr-<number>` commit status written by `github-actions[bot]`.
Trusted analysis of this repository's own branches and of `master` is unchanged.

Constraints to keep:

- Never execute anything from the pull request in `sonar-pr.yaml`. `actions/checkout` refuses fork
  code under `workflow_run`; sources are fetched with plain `git` without config, hooks or symlinks.
- The base is derived from the run's `created_at` (first-parent history of `master`), never from
  anything the pull request writes. It goes by committer date, so it can pick a commit the tests never
  saw: one committed before the run but pushed to `master` after it, or one missing from GitHub's
  merge because `master` moved just before the run. Coverage lines of files changed there can be off.
- Authorisation of `/sonar review` uses `author_association`. That matches write access while the
  repository belongs to a personal account; under an organisation `MEMBER` and `COLLABORATOR` (outside
  collaborators with read or triage roles) would be too broad.
- SonarQube Cloud documents analysis of the PR branch head. This analyses the merge of head and base,
  as the existing `CodeCov` job does, because that is what coverage was measured on.
- `pull_request_target` is not used; `sonar-pr-ready.yaml` carries the draft-to-ready event.

A failed quality-gate step still passes its verdict on: the runner (checked at actions/runner
`75697f7`) processes composite and job outputs after a failed step.

Unverified until it runs from `master`: event delivery, fork decoration, coverage import through the
rewritten `<source>` path, and Dependabot.
