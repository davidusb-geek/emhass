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
- GitHub records no exact base for a test run. A run object carries only the pull request head SHA;
  `merge_commit_sha` of a pull request is its current test merge, not the one a run used; the checkout
  log, artifacts and files of a run come from the pull request's own workflow (contributor-edited for
  forks). So the base stays inferred; do not add state to prove it.
- No per-pull-request locking: a concurrency group keeps one pending job, so it could drop a run's
  report or request. `report` checks for a newer run, writes, re-reads and restores a newer run's
  status if it was overwritten (statuses cannot be written conditionally, so a small window remains).
  Two requests started within seconds of each other can both pass the "already running" check. The
  scan job's cancellation group keeps one scan per pull request, but the scan that starts last wins,
  not the newest run. The other run's report then publishes `superseded`, and the winning run's
  report can stop without publishing its verdict because a newer run's status exists, which leaves
  `superseded` in place of a finished result. In the reproduced sequence the cancelled scan's
  run publishes `superseded`, not a pass. Status writes are not atomic and GitHub offers no
  conditional write, so other interleavings are not ruled out. Recover by commenting
  `/sonar review` again. Such requests can also add a duplicate reply or one attempt past the cap. The restore step can itself race: an older report that saved a newer run's `running` status can write it back after that run has finished, leaving the check pending until another request. The shared reply is checked against the head read at the start of the report, so a new commit just before the write can leave a reply for the old head until the newer run reports. Both are accepted: a lock would need state outside GitHub.
- A pull request from a deleted fork is never analysed: a run of a deleted fork has no repository, so nothing ties
  any run to the pull request. `resolve` answers it as `unavailable` before looking for coverage or queueing, and
  replaces a queued status. Do not infer attribution from the actor, branch or commit.
- Writes that create something are never retried after an ambiguous failure (only after HTTP 429).
- The head branch is never sanitised in part: it is passed on exactly or replaced by `pr-<number>`,
  because Sonar settings text is parsed and branch names are contributor-controlled.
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
